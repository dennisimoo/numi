"""Run Numi the way the calculator will: generate until <res>, compute the expression with the
calculator tool, append the result + </res>, keep going until <|end|>. Also scores held-out math."""
import sys, re, json, math, argparse, pathlib, torch
HERE = pathlib.Path(__file__).parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "gen"))
from model import Numi, Config
from calc import run as calc_run
from score import correct
import sentencepiece as spm


class Bot:
    def __init__(self, ckpt, tok, device="cpu"):
        d = torch.load(ckpt, map_location=device)
        self.m = Numi(Config(**d["cfg"])).to(device).eval()
        self.m.load_state_dict(d["model"])
        self.sp = spm.SentencePieceProcessor(model_file=tok)
        self.id = {s: self.sp.piece_to_id(s) for s in ["<|user|>", "<|bot|>", "<|end|>", "<calc>", "<res>", "</res>"]}
        self.dev = device

    @torch.no_grad()
    def reply(self, history, user, max_new=120, rep=1.15, ctx=None):
        ctx = ctx or self.m.cfg.ctx
        toks = []
        for u, b in history:
            toks += [self.id["<|user|>"]] + self.sp.encode(u) + [self.id["<|bot|>"]] + b + [self.id["<|end|>"]]
        toks += [self.id["<|user|>"]] + self.sp.encode(user) + [self.id["<|bot|>"]]
        start = len(toks)
        for _ in range(max_new):
            x = torch.tensor([toks[-ctx:]], device=self.dev)
            lg = self.m(x)[0, -1].float()
            gen = toks[start:]
            for t in set(gen):  # mild repetition penalty on generated text only
                if t not in self.id.values() and not self.sp.id_to_piece(t).strip("▁").isdigit():
                    lg[t] = lg[t] / rep if lg[t] > 0 else lg[t] * rep
            lg[self.id["</res>"]] = -1e9  # only the tool may close a result
            nt = int(lg.argmax())
            if nt == self.id["<|end|>"]:
                break
            toks.append(nt)
            if nt == self.id["<res>"]:
                seg = toks[start:]
                ci = max(i for i, t in enumerate(seg) if t == self.id["<calc>"]) if self.id["<calc>"] in seg else None
                expr = self.sp.decode(seg[ci + 1:-1]) if ci is not None else ""
                toks += self.sp.encode(calc_run(expr)) + [self.id["</res>"]]
        out = toks[start:]
        return out, self.pretty(out)

    def pretty(self, out):
        s = self.sp.decode([t for t in out])
        return s

    def show(self, out):
        """What the user sees on the calculator: tool calls hidden, results kept inline."""
        s = self.pretty(out)
        return re.sub(r"\s*<calc>.*?<res>.*?</res>\s*", " ", s).strip()


NUM = re.compile(r"-?\d+(?:\.\d+)?")


def final_numbers(text):
    tail = re.split(r"</res>", text)[-1]
    return sorted(round(float(x), 2) for x in NUM.findall(tail.replace(",", "")))


BATTERY = ["hi, how are you?", "who are you?", "tip 15% on 42", "20% off 80", "solve 2x+3=11", "7*8",
           "whats 17 times 23", "a train goes 300 km in 2.5 hours, how fast", "area of a circle radius 5",
           "convert 26 miles to km", "what is a derivative", "what is the pythagorean theorem", "why is the sky blue",
           "who won the world cup", "what is the capital of france", "write python code", "tell me a joke",
           "x^2-5x+6=0", "sqrt 144", "my test scores are 82 91 77 90, average?"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tok", required=True)
    ap.add_argument("--val", default=None); ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    bot = Bot(a.ckpt, a.tok, a.device)
    for q in BATTERY:
        out, raw = bot.reply([], q)
        print(f"Q: {q}\nA: {raw}\n")
    if a.val:
        items = json.load(open(a.val))
        math_items = [t for t in items if len(t) == 1 and "<calc>" in t[0]["assistant"]][: a.n]
        ok = tool_ok = 0
        for t in math_items:
            out, raw = bot.reply([], t[0]["user"])
            ok += correct(t[0]["assistant"], raw.split("</res>")[-1])
            tool_ok += "<calc>" in raw and "error" not in raw
        print(f"held-out math: final answer exact {ok}/{len(math_items)} = {ok/max(1,len(math_items)):.1%}; "
              f"used tool cleanly {tool_ok}/{len(math_items)}")
