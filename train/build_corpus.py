"""Turn generated + downloaded data into token streams for training.

Formats (special tokens are single pieces in the tokenizer):
  chat : <|user|>question<|bot|>answer<|end|>  (multi-turn: repeated)
  doc  : <|doc|>plain text<|end|>              (TinyStories / Simple Wikipedia, for fluency)
Loss mask: 1 on assistant text, <calc>, expressions, <res>, <|end|>; 0 on user text, on the tool result and
its closing </res> (the runtime inserts those, the model must never learn to invent results).
Outputs: tok.model, {split}.bin (uint16 tokens), {split}.mask (uint8)."""
import json, random, re, argparse, pathlib, numpy as np
import sentencepiece as spm

SPECIALS = ["<|user|>", "<|bot|>", "<|end|>", "<|doc|>", "<calc>", "<res>", "</res>"]


def chat_text(turns):
    return "".join(f"<|user|>{t['user'].strip()}<|bot|>{t['assistant'].strip()}<|end|>" for t in turns)


def load_chat(path, limit=None):
    out = []
    for i, line in enumerate(open(path)):
        if limit and i >= limit:
            break
        r = json.loads(line)
        turns = r.get("turns") or [{"user": r["user"], "assistant": r["assistant"]}]
        out.append(("chat", r.get("type", "?"), turns))
    return out


def load_docs(raw):
    docs = []
    ts = pathlib.Path(raw) / "TinyStoriesV2-GPT4-train.txt"
    if ts.exists():
        buf = []
        with open(ts, errors="ignore") as f:
            for line in f:
                if "<|endoftext|>" in line:
                    s = " ".join(buf).strip()
                    if 100 < len(s) < 1200:
                        docs.append(("doc", "tinystories", s))
                    buf = []
                else:
                    buf.append(line.strip())
    sw = pathlib.Path(raw) / "simplewiki.jsonl"
    if sw.exists():
        for line in open(sw):
            t = json.loads(line)["text"]
            # first paragraph(s) only, short and clean
            paras = [p.strip() for p in t.split("\n") if len(p.strip()) > 80]
            s = " ".join(paras[:2])[:900]
            if len(s) > 150:
                docs.append(("doc", "simplewiki", s))
    return docs


def encode(sp, item, ids):
    """Return (tokens, mask) for one item."""
    kind = item[0]
    U, B, E, D, RES, RESC = (ids[s] for s in ["<|user|>", "<|bot|>", "<|end|>", "<|doc|>", "<res>", "</res>"])
    if kind == "doc":
        t = [D] + sp.encode(item[2]) + [E]
        return t, [1] * len(t)
    toks, mask = [], []
    for turn in item[2]:
        u = sp.encode(turn["user"].strip())
        toks += [U] + u + [B]; mask += [0] * (len(u) + 2)
        # assistant: split on result spans so we can mask them
        a = turn["assistant"].strip()
        pos = 0
        for m in re.finditer(r"<res>(.*?)</res>", a):
            pre = sp.encode(a[pos:m.start()]) if m.start() > pos else []
            res = sp.encode(m.group(1))
            toks += pre + [RES] + res + [RESC]; mask += [1] * (len(pre) + 1) + [0] * (len(res) + 1)
            pos = m.end()
        tail = sp.encode(a[pos:]) if pos < len(a) else []
        toks += tail + [E]; mask += [1] * (len(tail) + 1)
    return toks, mask


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--raw", default="raw")
    ap.add_argument("--out", default="corpus")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--chat_epochs", type=int, default=3, help="repeat teacher data (it is small and precious)")
    ap.add_argument("--templates", type=int, default=300000)
    ap.add_argument("--doc_tokens", type=float, default=60e6, help="cap on doc tokens")
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(exist_ok=True)
    rng = random.Random(0)

    chat, tmpl = [], []
    for name in ["math", "math_ds", "open", "feel", "explain", "chat", "deflect", "multi"]:
        p = pathlib.Path(a.data) / f"{name}.jsonl"
        if p.exists():
            items = load_chat(p)
            print(name, len(items))
            chat += items
    if (pathlib.Path(a.data) / "templates.jsonl").exists():
        tmpl = load_chat(pathlib.Path(a.data) / "templates.jsonl", limit=a.templates)
        print("templates", len(tmpl))
    docs = load_docs(a.raw)
    print("docs", len(docs))
    rng.shuffle(chat); rng.shuffle(docs)

    # held-out split of the chat data for evaluation (never trained on)
    n_val = min(3000, len(chat) // 50)
    val_chat, chat = chat[:n_val], chat[n_val:]
    json.dump([c[2] for c in val_chat], open(out / "val_chat.json", "w"))

    # tokenizer: trained on a balanced sample; digits split so numbers are copied digit by digit
    sample = [chat_text(c[2]) for c in chat[:60000]] + [chat_text(c[2]) for c in tmpl[:10000]] + [d[2] for d in docs[:60000]]
    with open(out / "tok_train.txt", "w") as f:
        for s in sample:
            f.write(s.replace("\n", " ") + "\n")
    spm.SentencePieceTrainer.train(
        input=str(out / "tok_train.txt"), model_prefix=str(out / "tok"), vocab_size=a.vocab, model_type="bpe",
        user_defined_symbols=SPECIALS, split_digits=True, byte_fallback=True, character_coverage=0.9995,
        max_sentence_length=4000, num_threads=8, unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1,
        normalization_rule_name="identity", remove_extra_whitespaces=False, add_dummy_prefix=False, allow_whitespace_only_pieces=True)
    sp = spm.SentencePieceProcessor(model_file=str(out / "tok.model"))
    ids = {s: sp.piece_to_id(s) for s in SPECIALS}
    print("special ids", ids)

    def write(split, items):
        T, M = [], []
        for it in items:
            t, m = encode(sp, it, ids)
            T += t; M += m
        np.array(T, dtype=np.uint16).tofile(out / f"{split}.bin")
        np.array(M, dtype=np.uint8).tofile(out / f"{split}.mask")
        print(split, f"{len(T)/1e6:.1f}M tokens, {sum(M)/max(1,len(M)):.2f} trained fraction")
        return len(T)

    doc_items, ntok = [], 0
    for d in docs:
        if ntok > a.doc_tokens:
            break
        doc_items.append(d); ntok += len(d[2]) // 4
    train = chat * a.chat_epochs + tmpl + doc_items
    rng.shuffle(train)
    write("train", train)
    write("val", val_chat)
