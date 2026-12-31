"""Byte BPE for the two local HF tokenizer.json families. No ML dependencies."""
import codecs
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path


def tokenizer_dir(path):
    p = Path(path)
    if (p / 'tokenizer.json').is_file():
        return p
    if p.name == 'replay' and (p.parent / 'qwen/tokenizer.json').is_file():
        return p.parent / 'qwen'
    raise FileNotFoundError(p / 'tokenizer.json')


def _alphabet():
    keep = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    remap = iter(range(256, 512))
    return [chr(b if b in keep else next(remap)) for b in range(256)]


BYTE = _alphabet()
INV = {c: b for b, c in enumerate(BYTE)}


def _category(c):
    if c.isascii() or c.isspace():
        return c
    return {'L': 'x', 'N': '0'}.get(unicodedata.category(c)[0], '.')


class Tokenizer:
    def __init__(self, path):
        p = Path(path)
        doc = json.loads((p if p.is_file() else tokenizer_dir(p) / 'tokenizer.json').read_bytes())
        bpe = doc['model']
        if bpe['type'] != 'BPE':
            raise ValueError('expected byte-level BPE')
        self.vocab = bpe['vocab']
        self.reverse = {v: k for k, v in self.vocab.items()}
        self.ranks = {tuple(m.split(' ') if isinstance(m, str) else m): i
                      for i, m in enumerate(bpe['merges'])}
        self.special = {t['content']: t['id'] for t in doc['added_tokens']}
        self.by_id = {v: k for k, v in self.special.items()}
        self.split = re.compile('(' + '|'.join(map(re.escape, sorted(self.special, key=len, reverse=True))) + ')')
        self.nfc = (doc.get('normalizer') or {}).get('type') == 'NFC'
        pattern = doc['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
        self.pattern = re.compile(pattern.replace(r'\p{L}', 'A-Za-z').replace(r'\p{N}', '0-9')
                                  .replace('|0-9', '|[0-9]').replace('?A-Za-z+', '?[A-Za-z]+'))
        self.bos = self.special.get('<|begin_of_text|>')
        self.stop = {v for k, v in self.special.items()
                     if k in ('<|endoftext|>', '<|im_end|>', '<|end_of_text|>', '<|eot_id|>')}
        self._merge = lru_cache(32768)(self._merge)

    def _merge(self, text):
        parts = [BYTE[b] for b in text.encode()]
        while len(parts) > 1:
            rank, i = min((self.ranks.get((a, b), 10**9), i)
                          for i, (a, b) in enumerate(zip(parts, parts[1:])))
            if rank == 10**9:
                break
            parts[i:i+2] = [parts[i] + parts[i+1]]
        return tuple(self.vocab[p] for p in parts)

    def encode(self, text, add_special_tokens=False):
        result = [self.bos] if add_special_tokens and self.bos is not None else []
        for part in self.split.split(text):
            if part in self.special:
                result.append(self.special[part])
                continue
            if self.nfc:
                part = unicodedata.normalize("NFC", part)
            # One code point in the category proxy per code point of the input.
            proxy = part if part.isascii() else ''.join(map(_category, part))
            for m in self.pattern.finditer(proxy):
                result.extend(self._merge(part[m.start():m.end()]))
        return result

    def token_bytes(self, i):
        if i in self.by_id:
            return self.by_id[i].encode()
        return bytes(INV[c] for c in self.reverse[i]) if i in self.reverse else b''

    def decode(self, ids):
        return b''.join(map(self.token_bytes, ids)).decode(errors='replace')

    def decoder(self):
        return codecs.getincrementaldecoder('utf8')('replace')
