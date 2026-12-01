"""Numi: a Llama-style decoder sized for a NumWorks N0120 (.nwa apps get ~100 KB heap, ~2.5 MB flash).
One shared key/value head (MQA) keeps the per-token cache tiny; tied embeddings save flash."""
from dataclasses import dataclass, asdict
import math, torch, torch.nn as nn, torch.nn.functional as F


@dataclass
class Config:
    vocab: int = 4096
    dim: int = 224
    layers: int = 6
    heads: int = 7
    kv_heads: int = 1
    ffn: int = 576
    ctx: int = 256
    rope_base: float = 10000.0


def rope_cache(cfg, device):
    hd = cfg.dim // cfg.heads
    inv = 1.0 / (cfg.rope_base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(cfg.ctx, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    # interleaved pairs (x0,x1),(x2,x3)... -- same convention as llama2.c, mirrored in the C engine
    x1, x2 = x[..., 0::2], x[..., 1::2]
    T = x.shape[-2]
    c, s = cos[:T], sin[:T]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


class Block(nn.Module):
    def __init__(s, cfg):
        super().__init__()
        s.h, s.kvh, s.hd = cfg.heads, cfg.kv_heads, cfg.dim // cfg.heads
        s.attn_norm, s.ffn_norm = nn.RMSNorm(cfg.dim, eps=1e-5), nn.RMSNorm(cfg.dim, eps=1e-5)
        s.wq = nn.Linear(cfg.dim, cfg.heads * s.hd, bias=False)
        s.wk = nn.Linear(cfg.dim, cfg.kv_heads * s.hd, bias=False)
        s.wv = nn.Linear(cfg.dim, cfg.kv_heads * s.hd, bias=False)
        s.wo = nn.Linear(cfg.heads * s.hd, cfg.dim, bias=False)
        s.w1 = nn.Linear(cfg.dim, cfg.ffn, bias=False)  # gate
        s.w3 = nn.Linear(cfg.dim, cfg.ffn, bias=False)  # up
        s.w2 = nn.Linear(cfg.ffn, cfg.dim, bias=False)  # down

    def forward(s, x, cos, sin):
        B, T, D = x.shape
        h = s.attn_norm(x)
        q = s.wq(h).view(B, T, s.h, s.hd).transpose(1, 2)
        k = s.wk(h).view(B, T, s.kvh, s.hd).transpose(1, 2)
        v = s.wv(h).view(B, T, s.kvh, s.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = s.h // s.kvh
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.wo(a.transpose(1, 2).reshape(B, T, D))
        h = s.ffn_norm(x)
        return x + s.w2(F.silu(s.w1(h)) * s.w3(h))


class Numi(nn.Module):
    def __init__(s, cfg: Config):
        super().__init__()
        s.cfg = cfg
        s.tok = nn.Embedding(cfg.vocab, cfg.dim)
        s.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        s.norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        s.apply(s._init)
        for n, p in s.named_parameters():
            if n.endswith("wo.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.layers))
        s._rope = None

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(s, idx):
        if s._rope is None or s._rope[0].device != idx.device:
            s._rope = rope_cache(s.cfg, idx.device)
        cos, sin = s._rope
        x = s.tok(idx)
        for b in s.blocks:
            x = b(x, cos, sin)
        return s.norm(x) @ s.tok.weight.T  # tied output head

    def n_params(s):
        return sum(p.numel() for p in s.parameters())


def flash_bytes_q4(model):
    """Approximate size on the calculator: matrices in Q4 (4 bits + one fp16 scale per 32), norms fp32."""
    tot = 0
    for n, p in model.named_parameters():
        tot += p.numel() * 4.5 / 8 if p.dim() == 2 else p.numel() * 4
    return int(tot)


def kv_bytes_per_token(cfg):
    return cfg.layers * 2 * cfg.kv_heads * (cfg.dim // cfg.heads)  # int8 cache


if __name__ == "__main__":
    for c in [Config(), Config(dim=192, layers=9, heads=6, ffn=512), Config(dim=320, layers=8, heads=10, ffn=864)]:
        m = Numi(c)
        print(asdict(c), f"params={m.n_params()/1e6:.2f}M flash_q4={flash_bytes_q4(m)/1e6:.2f}MB "
              f"kv/token={kv_bytes_per_token(c)}B ctx160_kv={kv_bytes_per_token(c)*160/1024:.0f}KB")
