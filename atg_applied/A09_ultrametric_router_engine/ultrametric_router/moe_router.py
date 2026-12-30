"""Haar gate tree. The guard applies to scalar feedback, not hard loads."""
import math
import torch
from torch import nn
from .geometry import real


def guarded_gain(cap, feedback, gain=1.0, margin=0.1):
    """Real-arithmetic gain rule; not a floating-point contraction proof.

    Reject a margin already lost in binary64. contrasts also checks the
    rounded feedback coefficient in the working dtype for recurrent updates; neither check bounds
    all intermediate rounding or guarantees nonzero machine probabilities.
    """
    cap, feedback, gain, margin = map(real, (cap, feedback, gain, margin))
    if min(cap, feedback, gain, margin) <= 0:
        raise ValueError("finite positive parameters required")
    if margin >= 1:
        raise ValueError("margin must be below one")
    safe = min(gain, (1 - margin) / feedback,
               (1 - margin) * math.sqrt(2 * math.log(2)) / cap)
    if not 0 < safe * feedback < 1:
        raise ValueError("guard not representable in binary64")
    return safe


def haar(experts):
    rows = []
    width = experts
    while width > 1:
        for j in range(0, experts, width):
            row = torch.zeros(experts)
            row[j:j+width//2] = width ** -0.5
            row[j+width//2:j+width] = -(width ** -0.5)
            rows.append(row)
        width //= 2
    return torch.stack(rows)


class UltrametricMoERouter(nn.Module):
    """Return (indices, normalized weights), each shaped (*tokens, top_k).

    log_probs(x) exposes the full distribution. guarded limits gain; capped
    defaults to guarded and controls the tanh cap independently. In particular
    guarded=True, capped=False is gain-only: no soft probability floor or
    bounded-increment clock interpretation. No capacity drops.
    """
    def __init__(self, dim, num_experts=8, top_k=2, *, cap=1.0, feedback=1.25,
                 gain=1.0, margin=0.1, steps=3, guarded=True, capped=None):
        super().__init__()
        if type(num_experts) is not int or num_experts < 2 or num_experts & (num_experts-1):
            raise ValueError("use a power of two >= 2")
        if type(top_k) is not int or not 1 <= top_k <= num_experts:
            raise ValueError("invalid top_k")
        if type(steps) is not int or steps < 1 or type(dim) is not int or dim < 1:
            raise ValueError("invalid dimensions or steps")
        safe = guarded_gain(cap, feedback, gain, margin)
        self.proj = nn.Linear(dim, num_experts, bias=False)
        self.register_buffer("basis", haar(num_experts))
        self.top_k, self.steps, self.guarded = top_k, steps, guarded
        self.feedback, self.cap = float(feedback), float(cap)
        self.capped = guarded if capped is None else bool(capped)
        self.gamma = safe if guarded else float(gain)
        self.depth = num_experts.bit_length() - 1

    def contrasts(self, b):
        """Check the stored scalar product, not the derivative of rounded ops."""
        if self.guarded and self.steps > 1 and torch.is_tensor(b):
            g = b.new_tensor(self.gamma)
            f = b.new_tensor(self.feedback)
            if not 0 < (g * f).item() < 1:
                raise ValueError("guard not representable in working dtype")
        x = torch.zeros_like(b)
        for _ in range(self.steps):
            z = b + self.feedback * x
            phi = self.cap * torch.tanh(z / self.cap) if self.capped else z
            a = self.gamma * phi
            x = torch.tanh(a)
        return a

    def log_probs(self, x):
        if not torch.isfinite(x.detach()).all():
            raise ValueError("nonfinite router input")
        b = self.proj(x) @ self.basis.T
        if not torch.isfinite(b.detach()).all():
            raise ValueError("nonfinite Haar contrast")
        a = self.contrasts(b)
        path = a.new_zeros((*a.shape[:-1], 1))
        for level in range(self.depth):
            n = 1 << level
            z = a[..., n-1:2*n-1]
            log_branch = torch.stack((z, -z), dim=-1).log_softmax(-1)
            path = (path.unsqueeze(-1) + log_branch).flatten(-2)
        if not torch.isfinite(path.detach()).all():
            raise ValueError("nonfinite path score")
        return path

    def forward(self, x, bias=None):
        """Finite floating bias affects rank only; topk ties are backend-defined."""
        logp = self.log_probs(x)
        ranking = logp.detach()
        if bias is not None:
            if (not torch.is_tensor(bias) or not bias.is_floating_point()
                    or bias.shape != (logp.size(-1),) or bias.device != logp.device
                    or not torch.isfinite(bias.detach()).all()):
                raise ValueError("expected one finite ranking bias per expert")
            ranking = ranking + bias.detach()
            if not torch.isfinite(ranking).all():
                raise ValueError("nonfinite biased ranking")
        idx = ranking.topk(self.top_k, dim=-1).indices
        return idx, logp.gather(-1, idx).softmax(-1)
