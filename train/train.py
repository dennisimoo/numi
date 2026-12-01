"""Train Numi on packed token streams with a loss mask. Works on CUDA (H100) or MPS (Mac)."""
import os, sys, time, math, json, argparse, pathlib, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from model import Numi, Config, flash_bytes_q4, kv_bytes_per_token
from dataclasses import asdict

ap = argparse.ArgumentParser()
ap.add_argument("--corpus", default="corpus")
ap.add_argument("--out", default="ckpt/numi.pt")
ap.add_argument("--dim", type=int, default=224); ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--heads", type=int, default=7); ap.add_argument("--kv_heads", type=int, default=1)
ap.add_argument("--ffn", type=int, default=576); ap.add_argument("--ctx", type=int, default=256)
ap.add_argument("--batch", type=int, default=128); ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--tokens", type=float, default=300e6, help="total training tokens")
ap.add_argument("--warmup", type=float, default=0.02); ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--qat_frac", type=float, default=0.0, help="final fraction of training with fake-Q4 weights")
ap.add_argument("--compile", action="store_true")
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "mps"
torch.manual_seed(0)
C = pathlib.Path(a.corpus)
tr = np.memmap(C / "train.bin", dtype=np.uint16, mode="r"); trm = np.memmap(C / "train.mask", dtype=np.uint8, mode="r")
va = np.memmap(C / "val.bin", dtype=np.uint16, mode="r"); vam = np.memmap(C / "val.mask", dtype=np.uint8, mode="r")
import sentencepiece as spm
vocab = spm.SentencePieceProcessor(model_file=str(C / "tok.model")).vocab_size()

cfg = Config(vocab=vocab, dim=a.dim, layers=a.layers, heads=a.heads, kv_heads=a.kv_heads, ffn=a.ffn, ctx=a.ctx)
model = Numi(cfg).to(dev)
print(asdict(cfg), f"params {model.n_params()/1e6:.2f}M, Q4 flash {flash_bytes_q4(model)/1e6:.2f}MB, "
      f"kv {kv_bytes_per_token(cfg)}B/token, train {len(tr)/1e6:.0f}M tok, device {dev}", flush=True)

decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0}],
                        lr=a.lr, betas=(0.9, 0.95), fused=(dev == "cuda"))
fwd = torch.compile(model) if a.compile else model
steps = int(a.tokens // (a.batch * a.ctx))
warm = max(1, int(steps * a.warmup))
qat_start = int(steps * (1 - a.qat_frac)) if a.qat_frac > 0 else steps + 1


def lr_at(s):
    if s < warm:
        return a.lr * s / warm
    p = (s - warm) / max(1, steps - warm)
    return a.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * p)))


def get_batch(data, mask, B):
    ix = np.random.randint(0, len(data) - a.ctx - 1, B)
    x = np.stack([data[i:i + a.ctx] for i in ix]).astype(np.int64)
    y = np.stack([data[i + 1:i + 1 + a.ctx] for i in ix]).astype(np.int64)
    m = np.stack([mask[i + 1:i + 1 + a.ctx] for i in ix]).astype(np.float32)
    return (torch.from_numpy(x).to(dev, non_blocking=True), torch.from_numpy(y).to(dev, non_blocking=True),
            torch.from_numpy(m).to(dev, non_blocking=True))


def loss_fn(logits, y, m):
    l = F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), reduction="none")
    return (l * m.view(-1)).sum() / m.sum().clamp(min=1)


def fake_q4_(model, store):
    """Quantization-aware training: swap weights for their Q4_0 round-trip (group 32), keep fp32 masters."""
    for n, p in model.named_parameters():
        if p.dim() == 2:
            store[n] = p.data.clone()
            w = p.data.view(-1, 32)
            scale = w.abs().amax(1, keepdim=True) / 7.0 + 1e-12
            p.data.copy_((torch.clamp(torch.round(w / scale), -8, 7) * scale).view_as(p))


def restore_(model, store):
    for n, p in model.named_parameters():
        if n in store:
            p.data.copy_(store[n])


@torch.no_grad()
def evaluate(n=40):
    model.eval()
    ls = []
    for _ in range(n):
        x, y, m = get_batch(va, vam, 64)
        with torch.autocast(dev, dtype=torch.bfloat16):
            ls.append(loss_fn(fwd(x), y, m).item())
    model.train()
    return sum(ls) / len(ls)


pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
log = open(pathlib.Path(a.out).with_suffix(".log"), "a")
t0 = time.time()
for s in range(steps + 1):
    for g in opt.param_groups:
        g["lr"] = lr_at(s)
    x, y, m = get_batch(tr, trm, a.batch)
    store = {}
    if s >= qat_start:
        fake_q4_(model, store)
    with torch.autocast(dev, dtype=torch.bfloat16):
        loss = loss_fn(fwd(x), y, m)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    if store:
        restore_(model, store)  # straight-through: gradient computed at Q4 weights, applied to fp32 masters
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if s % 200 == 0 or s == steps:
        msg = f"step {s}/{steps} loss {loss.item():.3f} lr {lr_at(s):.2e} {(time.time()-t0)/60:.1f}min"
        if s % 1000 == 0 or s == steps:
            msg += f" val {evaluate():.3f}"
        print(msg, flush=True); log.write(msg + "\n"); log.flush()
    if s > 0 and (s % 5000 == 0 or s == steps):
        torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "step": s, "args": vars(a)}, a.out)
print("done", a.out)
