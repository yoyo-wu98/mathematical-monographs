"""Offline byte-code LM, real domain adaptation, and a controlled inverse problem."""
import hashlib
import math
import sysconfig
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

WIDTH, CTX, HEADS, RANK = 48, 48, 4, 4
BATCH = {"A": 4, "B": 8, "C-noisy": 8, "C-clean": 256, "A-low": 4, "B-noisy": 4}

# Disjoint source files rather than overlapping random-window splits.
FILES = {
    "A-train": "ast.py base64.py calendar.py csv.py dataclasses.py difflib.py "
               "enum.py fractions.py functools.py inspect.py ipaddress.py pprint.py "
               "random.py shutil.py statistics.py tarfile.py typing.py",
    "A-pilot": "textwrap.py tokenize.py",
    "A-test": "argparse.py",
    "B-train": "email/message.py email/generator.py email/feedparser.py "
               "email/_header_value_parser.py email/contentmanager.py email/header.py",
    "B-pilot": "email/utils.py",
    "B-test": "email/headerregistry.py",
}


def corpus(split, manifest):
    root = Path(sysconfig.get_path("stdlib"))
    chunks = []
    for name in FILES[split].split():
        content = (root / name).read_bytes()
        manifest[name] = hashlib.sha256(content).hexdigest()
        chunks.append(content)
    return torch.frombuffer(bytearray(b"\n".join(chunks)), dtype=torch.uint8).long()


def windows(tokens, batch, rng):
    idx = torch.randint(len(tokens) - CTX, (batch, 1), generator=rng)
    data = tokens[idx + torch.arange(CTX + 1)]
    return data[:, :-1], data[:, 1:]


class Adapter(nn.Module):
    def __init__(self, frozen):
        super().__init__()
        self.frozen = frozen
        self.down = nn.Linear(frozen.in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, frozen.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.frozen(x) + self.up(self.down(x)) * 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH, bias=False)
        self.out = nn.Linear(WIDTH, WIDTH, bias=False)
        self.ff = nn.Sequential(nn.Linear(WIDTH, 2 * WIDTH), nn.GELU(),
                                nn.Linear(2 * WIDTH, WIDTH))

    def forward(self, x):
        b, t, w = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, HEADS, w // HEADS).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(h.transpose(1, 2).reshape(b, t, w))
        return x + self.ff(self.ln2(x))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token, self.pos = nn.Embedding(256, WIDTH), nn.Embedding(CTX, WIDTH)
        self.blocks = nn.Sequential(Block(), Block())
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 256, bias=False)

    def forward(self, x):
        z = self.token(x) + self.pos(torch.arange(x.shape[1]))
        return self.head(self.norm(self.blocks(z)))

    def adapt(self, checkpoint):
        self.load_state_dict(checkpoint)
        self.requires_grad_(False)
        for layer in self.blocks:
            layer.qkv = Adapter(layer.qkv)
            layer.ff[0] = Adapter(layer.ff[0])


def token_loss(model, x, y):
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten())


def pretrain(tokens, steps):
    torch.random.default_generator.manual_seed(391)
    rng = torch.Generator().manual_seed(392)
    model = LM()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, foreach=False)
    losses = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = token_loss(model, *windows(tokens, 16, rng))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return model.state_dict(), [losses[0], losses[-1]]


def factor_data(clean, test):
    # Fixed planted map, singular values proportional to j^-1.25.
    d = 64
    gen = torch.Generator().manual_seed(450)
    def rand(rows, rng=gen):
        return torch.randn(rows, d, generator=rng)
    u, v = (torch.linalg.qr(rand(d)).Q for _ in range(2))
    s = torch.arange(1., d + 1).pow(-1.25)
    w = (u * (s * (math.sqrt(d) / s.norm()))) @ v.T
    x = rand(256 if clean else 2048)
    y = x @ w
    if not clean:
        y.add_(rand(len(x)), alpha=2.)
    val = rand(512, torch.Generator().manual_seed(452 if test else 451))
    return (x, y), (val, val @ w)


class Task:
    def __init__(self, name, test, data, base):
        self.name = name
        self.batch = BATCH[name]
        self.base = base
        if name[0] in ("A", "B"):
            self.train = data[name[0] + "-train"]
            tokens = data[name[0] + ("-test" if test else "-pilot")]
            # 96 nonoverlapping chunks spanning the entire held file(s).
            idx = torch.linspace(0, len(tokens) - CTX - 1, 96).long()
            chunk = tokens[idx[:, None] + torch.arange(CTX + 1)]
            self.val = chunk[:, :-1], chunk[:, 1:]
        else:
            self.train, self.val = factor_data(name == "C-clean", test)

    def instance(self, seed):
        torch.random.default_generator.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed + 10000)
        if self.name[0] in ("A", "B"):
            model = LM()
            if self.name.startswith("B"):
                model.adapt(self.base)
            elif self.name == "A-low":
                model.load_state_dict(self.base)

            def batch_loss(rng=gen, *, halves=False):
                x, y = windows(self.train, self.batch, rng)
                if self.name == "B-noisy":
                    # Corrupt the input only, never targets or validation.
                    x = torch.where(torch.rand(x.shape, generator=rng) < .15,
                                    torch.randint(256, x.shape, generator=rng), x)
                if halves:
                    return tuple(token_loss(model, a, b) for a, b in zip(x.chunk(2), y.chunk(2)))
                return token_loss(model, x, y)
            def val_loss():
                return token_loss(model, *self.val)
        else:
            model = nn.Sequential(*(nn.Linear(64, 64, bias=False) for _ in range(3)))
            x, y = self.train
            def batch_loss(rng=gen, *, halves=False):
                if self.name == "C-clean":
                    return F.mse_loss(model(x), y)
                i = torch.randint(len(x), (self.batch,), generator=rng)
                if halves:
                    return tuple(F.mse_loss(model(x[j]), y[j]) for j in i.chunk(2))
                return F.mse_loss(model(x[i]), y[i])
            def val_loss():
                return F.mse_loss(model(self.val[0]), self.val[1])
        return model, batch_loss, val_loss
