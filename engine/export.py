"""Export a trained checkpoint + tokenizer to the calculator blob (numi.bin) and a C array (numi_model.c).
Layout (little endian):
  header: "NUMI" u32 version, u32 vocab, dim, layers, heads, kv_heads, ffn, ctx, special ids x7
  tokenizer: u32 offsets[vocab+1] into piece bytes; f32 scores[vocab]; u16 sorted_ids[vocab]; piece bytes (padded to 4)
  weights: tok(Q4) | per layer: attn_norm f32, wq, wk, wv, wo (Q4), ffn_norm f32, w1, w3, w2 (Q4) | norm f32
  Q4 block (32 weights): f16 scale, 16 bytes (low nibble = even index), value = (nibble-8)*scale"""
import sys, struct, argparse, pathlib, numpy as np, torch
import sentencepiece as spm

SPECIALS = ["<|user|>", "<|bot|>", "<|end|>", "<|doc|>", "<calc>", "<res>", "</res>"]


def q4(w):
    w = w.detach().float().cpu().numpy().reshape(-1, 32)
    scale = np.abs(w).max(1, keepdims=True) / 7.0
    scale = np.where(scale == 0, 1e-12, scale).astype(np.float16).astype(np.float32)
    q = np.clip(np.round(w / scale), -8, 7).astype(np.int8) + 8
    out = bytearray()
    for b in range(w.shape[0]):
        out += np.float16(scale[b, 0]).tobytes()
        qq = q[b]
        out += bytes(((qq[0::2] & 15) | ((qq[1::2] & 15) << 4)).astype(np.uint8))
    return bytes(out)


def q4_fast(w):
    w = w.detach().float().cpu().numpy().reshape(-1, 32)
    scale = (np.abs(w).max(1, keepdims=True) / 7.0)
    scale = np.where(scale == 0, 1e-12, scale).astype(np.float16)
    q = (np.clip(np.round(w / scale.astype(np.float32)), -8, 7).astype(np.int16) + 8).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    blocks = np.concatenate([scale.view(np.uint8).reshape(-1, 2), packed], axis=1)
    return blocks.tobytes()


def f32(t):
    return t.detach().float().cpu().numpy().astype("<f4").tobytes()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tok", required=True)
    ap.add_argument("--out", default="numi.bin"); ap.add_argument("--carray", default=None)
    ap.add_argument("--ctx", type=int, default=128, help="context the device will use")
    a = ap.parse_args()
    d = torch.load(a.ckpt, map_location="cpu")
    cfg, sd = d["cfg"], d["model"]
    sp = spm.SentencePieceProcessor(model_file=a.tok)
    V = sp.vocab_size()
    blob = bytearray(b"NUMI")
    blob += struct.pack("<8I", 1, V, cfg["dim"], cfg["layers"], cfg["heads"], cfg["kv_heads"], cfg["ffn"], a.ctx)
    blob += struct.pack("<7I", *[sp.piece_to_id(s) for s in SPECIALS])
    pieces = [sp.id_to_piece(i).encode("utf-8") for i in range(V)]
    offs, acc = [], 0
    for p in pieces:
        offs.append(acc); acc += len(p)
    offs.append(acc)
    blob += struct.pack(f"<{V+1}I", *offs)
    blob += struct.pack(f"<{V}f", *[sp.get_score(i) for i in range(V)])
    order = sorted(range(V), key=lambda i: pieces[i])
    blob += struct.pack(f"<{V}H", *order)
    pb = b"".join(pieces)
    blob += pb + b"\0" * ((-len(pb)) % 4)
    while len(blob) % 4:
        blob += b"\0"
    blob += q4_fast(sd["tok.weight"])
    for l in range(cfg["layers"]):
        p = f"blocks.{l}."
        blob += f32(sd[p + "attn_norm.weight"])
        for n in ["wq", "wk", "wv", "wo"]:
            blob += q4_fast(sd[p + n + ".weight"])
        blob += f32(sd[p + "ffn_norm.weight"])
        for n in ["w1", "w3", "w2"]:
            blob += q4_fast(sd[p + n + ".weight"])
    blob += f32(sd["norm.weight"])
    pathlib.Path(a.out).write_bytes(blob)
    print(f"wrote {a.out}: {len(blob)/1e6:.3f} MB")
    if a.carray:
        with open(a.carray, "w") as f:
            f.write("#include <stdint.h>\n__attribute__((aligned(4))) const uint8_t numi_model[] = {\n")
            for i in range(0, len(blob), 32):
                f.write(",".join(str(b) for b in blob[i:i + 32]) + ",\n")
            f.write("};\nconst uint32_t numi_model_len = %d;\n" % len(blob))
        print("wrote", a.carray)
