"""Math tool-use data: Python picks problems + true answers, the teacher writes wording and steps,
Python runs every step through calc.py and keeps only samples that reproduce the true answers.

Rendered assistant text (special tokens: <calc> <res> </res>):
  Subtract 3 from both sides. <calc>11-3<res>8</res> Then divide by 2. <calc>8/2<res>4</res> So x = 4.
On the device the model writes up to <res>; the app computes the expression and appends RESULT</res>.
"""
import sys, re, json, math, random, argparse, concurrent.futures as cf, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from calc import evaluate, fmt, CalcError
from problems import sample_problem
from llm import chat, ROOT

SYSTEM = """You write training data for a tiny AI that lives inside a graphing calculator. It explains math
briefly and NEVER computes numbers in its head: every computed number comes from a calc step.

For each problem you get, write:
- "user": what a student would type, in the requested style, using EXACTLY the given numbers (you may write
  money as 12.50 or $12.50, percents as 15% or 15 percent). Even terse keypad input must be understandable to
  a person: name the thing ("slope (9,2) (5,-1)", "recipe 5 servings 2.4 cups, for 4?"), never bare numbers.
- "steps": 1-4 steps. Each step: {"say": one short sentence like a friendly tutor explaining the idea, specific
  to this problem (e.g. "18% tip means multiplying the bill by 0.18." or "Subtract 49 from both sides to get 7x
  alone."), never vague like "compute the requested value"; only use numbers that were given or already
  computed, "calc": an expression}.
  Expression rules: only numbers, + - * / ^ ( ), pi, sqrt(x), sin/cos/tan/asin/acos/atan (DEGREES), ln, log.
  Use given numbers and standard constants; to reuse the result of an earlier step n, write {n} inside
  calc (e.g. "{1}/7") instead of recomputing it. Write percents as decimals or /100. The LAST steps must produce the final answer(s).
- "final": one short friendly sentence giving the answer with units. Write each computed number ONLY as a
  placeholder {n} meaning the result of step n (1-based), or {n:2} meaning rounded to 2 decimals. Use {n:2} for
  all money and for long decimals; use {n} for whole numbers. Never write a computed number directly.
Vary sentence wording across items. Whole answer at most ~50 words. No LaTeX, no markdown.

Return JSON: {"items": [{"id": ..., "user": ..., "steps": [...], "final": ...}, ...]} with one item per problem."""

NUM = re.compile(r"(?<![\w.])-?\d+(?:,\d{3})*(?:\.\d+)?")


def nums(text):
    out = []
    for m in NUM.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def close(a, b):
    return math.isclose(a, b, rel_tol=2e-5, abs_tol=1e-6)


def fact_numbers(facts):
    vals = []
    for k, v in facts.items():
        if k in ("factor",):
            continue
        if isinstance(v, (int, float)):
            vals.append(abs(float(v)))
        elif isinstance(v, (list, tuple)):
            vals += [abs(float(x)) for x in v]
        elif isinstance(v, str):
            vals += [abs(x) for x in nums(v)]
    return vals


def render_final(final, results):
    def sub(m):
        n = int(m.group(1)) - 1
        if not 0 <= n < len(results):
            raise ValueError("bad placeholder")
        shown = fmt(results[n])  # the model can only copy digits the calculator displayed
        if not m.group(2) or "*" in shown:
            return shown
        return f"{float(shown):.{int(m.group(2))}f}"
    return re.sub(r"\{(\d+)(?::(\d))?\}", sub, final)


def validate(prob, item):
    user, steps, final = item.get("user", "").strip(), item.get("steps", []), item.get("final", "").strip()
    if not user or not steps or not final or len(user) > 220 or len(steps) > 5:
        return None, "shape"
    unums = [abs(x) for x in nums(user)]
    for f in fact_numbers(prob["facts"]):
        if not any(close(f, u) for u in unums):
            return None, "numbers_changed"
    results, parts = [], []
    allowed = set(unums) | {0, 1, 2, 3, 4, 10, 100, 1000, 60, 24, 9, 5, 32, 7}
    for s in steps:
        expr, say = str(s.get("calc", "")).strip(), str(s.get("say", "")).strip()
        try:
            expr = re.sub(r"\{(\d+)\}", lambda m: "(" + fmt(results[int(m.group(1)) - 1]) + ")"
                          if fmt(results[int(m.group(1)) - 1]).startswith("-") else fmt(results[int(m.group(1)) - 1]), expr)
        except IndexError:
            return None, "placeholder"
        try:
            v = evaluate(expr)
        except CalcError:
            return None, "calc_error"
        for x in nums(say):
            if not any(close(abs(x), a) for a in allowed):
                return None, "invented_number_in_say"
        allowed |= {abs(float(fmt(v).split("*")[0]))} | {abs(x) for x in nums(expr)}
        results.append(v)
        parts.append(f"{say} <calc>{expr}<res>{fmt(v)}</res>")
    for a in prob["answers"]:
        if not any(math.isclose(a, r, rel_tol=1e-4, abs_tol=1e-6) for r in results):
            return None, "wrong_answer"
    stripped = re.sub(r"\{\d+(?::\d)?\}", "", final)
    for x in nums(stripped):
        if not any(close(abs(x), a) for a in allowed):
            return None, "invented_number_in_final"
    try:
        fin = render_final(final, results)
    except ValueError:
        return None, "placeholder"
    return {"type": prob["type"], "user": user, "assistant": " ".join(parts) + " " + fin}, "ok"


MODEL = "gpt-6-luna"


def batch(seed, n):
    rng = random.Random(seed)
    probs = [sample_problem(rng) for _ in range(n)]
    listing = [{"id": i, "task": p["desc"], "numbers": p["facts"], "style": p["style"]} for i, p in enumerate(probs)]
    txt = chat(SYSTEM + "\n\nProblems:\n" + json.dumps(listing), model=MODEL, tag="math", json_mode=True, temperature=0.9)
    try:
        items = {it.get("id"): it for it in json.loads(txt).get("items", [])}
    except (json.JSONDecodeError, AttributeError):
        return [], {"bad_json": n}
    good, why = [], {}
    for i, p in enumerate(probs):
        it = items.get(i)
        if it is None:
            why["missing"] = why.get("missing", 0) + 1
            continue
        try:
            rec, reason = validate(p, it)
        except Exception:
            rec, reason = None, "exception"
        why[reason] = why.get(reason, 0) + 1
        if rec:
            good.append(rec)
    return good, why


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="problems to attempt")
    ap.add_argument("--per", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out", default=str(ROOT / "data" / "math.jsonl"))
    ap.add_argument("--model", default="gpt-6-luna")
    a = ap.parse_args()
    MODEL = a.model
    seeds = range(a.seed0, a.seed0 + a.n // a.per)
    tot, kept = {}, 0
    with open(a.out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(batch, s, a.per) for s in seeds]
        for k, fu in enumerate(cf.as_completed(futs)):
            try:
                good, why = fu.result()
            except Exception as e:
                why, good = {"request_error": a.per}, []
                print("ERR", repr(e)[:200], flush=True)
            for r in good:
                f.write(json.dumps(r) + "\n")
            kept += len(good)
            for k2, v in why.items():
                tot[k2] = tot.get(k2, 0) + v
            if k % 50 == 0:
                print(f"{k}/{len(futs)} kept={kept} {tot}", flush=True)
    print("DONE kept", kept, tot)
