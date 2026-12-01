"""Open-ended math data: Luna invents varied everyday/school questions (beyond our fixed problem types)
and writes tool-call solutions; a SECOND, independent Luna call solves the same questions; a sample is
kept only if the calculator-computed answer matches the independent answer."""
import sys, re, json, math, random, argparse, concurrent.futures as cf, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from calc import evaluate, fmt, CalcError
from gen_math import nums, close, render_final
from llm import chat, ROOT

TOPICS = [
    "shopping totals (several items at a price each)", "change from paying with a bill", "half / double / triple / a third of something",
    "time: seconds/minutes/hours/days/weeks conversions", "time until an event or elapsed time", "phone or laptop battery drain",
    "fuel economy and cost of a trip", "walking/biking/driving with time given in minutes", "cooking and recipe scaling",
    "splitting things fairly between friends", "how many items you can afford (use floor)", "how many boxes/buses needed (use ceil)",
    "sports stats (points per game, win percentage)", "video game scores, XP and levels", "allowance and saving money",
    "phone data plans and costs", "paint, tiles, fencing for a room or yard", "pizza and cake fractions left over",
    "comparing two numbers or fractions (compute both then compare)", "direct calculator input like 'sin 30', 'log 1000', "
    "'cos 60', 'ln 5', 'sqrt 50', '5^3', 'cube root 64'", "squares, cubes and powers of 2 or 10", "rounding money and measurements",
    "temperature changes and differences", "speed in m/s vs km/h", "heart rate, steps and calories", "exam scores and what you need on "
    "the final", "probability of simple events (dice, coins, cards) as fractions/decimals", "ratios and sharing in a ratio",
    "simple statistics: range, median of a short list (sort mentally only if 5 or fewer numbers), mean", "area and perimeter of "
    "everyday shapes", "volume of boxes, pools, cans", "exchange rates between currencies (rate given)", "unit price and best deal",
    "percent increase of prices and salaries", "tax and tip combined", "distance on a map with a scale", "sequences: nth term of an "
    "arithmetic sequence a+(n-1)d, sum of first n terms", "geometric growth: population or savings doubling", "exponent rules with "
    "numbers", "logs: solve 10^x = N or 2^x = N with log(N)/log(2)", "trig in real life: ramps, ladders, shadows, angles of elevation",
    "physics: speed, force, energy, power, density with numbers", "age puzzles solvable with one equation", "consecutive numbers "
    "summing to a total", "work rates (two people painting) with the 1/(1/a+1/b) formula", "percent of a class or group",
]
STYLES = ["very short keypad style (2-6 words)", "casual lowercase, maybe a typo", "a full sentence question",
          "a tiny story (max 2 sentences)", "text slang", "homework style"]

GEN = """You write training data for a tiny AI inside a graphing calculator. It explains briefly and NEVER computes
numbers in its head: every computed number comes from a calc step.

Invent {n} DIFFERENT questions about: {topic}. Style of the questions: {style}. Pick your own realistic numbers.
Each question must have one clear numeric answer (or two for comparisons).

For each write:
- "user": the question.
- "steps": 1-4 steps, each {{"say": one short tutor sentence specific to this problem (only numbers that appear in
  the question or earlier results), "calc": expression}}. Expressions: numbers, + - * / ^ ( ), pi, sqrt, sin/cos/tan/
  asin/acos/atan (DEGREES), ln, log (base 10), floor, ceil, round. Reuse step n's result by writing {{n}} (only inside calc, never in say), but prefer one combined
  expression (e.g. 18*20/60) over reusing a rounded decimal. Convert units
  inside the steps when needed (e.g. 90 minutes -> 90/60 hours).
- "final": one short friendly sentence with the answer and units, numbers ONLY as placeholders {{n}} (or {{n:2}} for
  2 decimals; use {{n:2}} for money and long decimals).
No LaTeX, no markdown. Return JSON: {{"items": [{{"user": ..., "steps": [...], "final": ...}}]}}"""

CHECK = """Solve each question independently and carefully. Give only the final numeric answer(s) for each, as numbers
(no units). For comparisons give both computed values. Return JSON: {{"answers": [[...], [...], ...]}} in the same
order, one list per question.

Questions:
{qs}"""


def build(item):
    user, steps, final = str(item.get("user", "")).strip(), item.get("steps", []), str(item.get("final", "")).strip()
    if not user or not steps or not final or len(user) > 220 or len(steps) > 5:
        return None
    unums = [abs(x) for x in nums(user)]
    allowed = set(unums) | {0, 1, 2, 3, 4, 5, 7, 9, 10, 12, 24, 32, 52, 60, 100, 360, 365, 1000, 3600}
    results, parts = [], []
    for s in steps:
        expr, say = str(s.get("calc", "")).strip(), str(s.get("say", "")).strip()
        if "{" in say or "}" in say:
            return None
        try:
            expr = re.sub(r"\{(\d+)\}", lambda m: (lambda r: f"({r})" if r.startswith("-") else r)(fmt(results[int(m.group(1)) - 1])), expr)
            v = evaluate(expr)
        except (CalcError, IndexError, ValueError):
            return None
        for x in nums(say):
            if not any(close(abs(x), a) for a in allowed):
                return None
        allowed |= {abs(float(fmt(v).split("*")[0]))} | {abs(x) for x in nums(expr)}
        if re.search(r"\.\d*(9999|0000)\d", fmt(v)):
            return None  # rounding artifact from reusing a rounded result
        results.append(v)
        parts.append(f"{say} <calc>{expr}<res>{fmt(v)}</res>")
    for x in nums(re.sub(r"\{\d+(?::\d)?\}", "", final)):
        if not any(close(abs(x), a) for a in allowed):
            return None
    try:
        fin = render_final(final, results)
    except (ValueError, IndexError):
        return None
    used = [int(m) - 1 for m in re.findall(r"\{(\d+)(?::\d)?\}", final)]
    if not used:
        return None
    answers = [results[i] for i in used if 0 <= i < len(results)]
    return {"type": "open", "user": user, "assistant": " ".join(parts) + " " + fin}, answers


def job(seed):
    rng = random.Random(seed)
    topic, style = rng.choice(TOPICS), rng.choice(STYLES)
    txt = chat(GEN.format(n=10, topic=topic, style=style) + f"\n(batch {seed})", tag="open_gen", json_mode=True)
    try:
        items = json.loads(txt).get("items", [])
    except (json.JSONDecodeError, AttributeError):
        return [], {"bad_json": 1}
    built = [(b, it) for it in items if (b := build(it))]
    if not built:
        return [], {"none_valid": len(items)}
    qs = "\n".join(f"{i+1}. {b[0]['user']}" for i, (b, _) in enumerate(built))
    try:
        ind = json.loads(chat(CHECK.format(qs=qs), tag="open_check", json_mode=True)).get("answers", [])
    except (json.JSONDecodeError, AttributeError):
        return [], {"bad_check_json": len(built)}
    keep, stats = [], {"generated": len(items), "valid_steps": len(built), "agree": 0}
    for (b, _), a in zip(built, ind):
        rec, ours = b
        try:
            theirs = [float(str(x).replace(",", "").replace("$", "").replace("%", "")) for x in (a if isinstance(a, list) else [a])]
        except ValueError:
            continue
        if ours and all(any(math.isclose(o, t, rel_tol=5e-3, abs_tol=0.011) for t in theirs) for o in ours):
            keep.append(rec); stats["agree"] += 1
    return keep, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=100); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out", default=str(ROOT / "data" / "open.jsonl"))
    a = ap.parse_args()
    tot, kept = {}, 0
    with open(a.out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, s) for s in range(a.seed0, a.seed0 + a.requests)]
        for k, fu in enumerate(cf.as_completed(futs)):
            try:
                recs, st = fu.result()
            except Exception as e:
                print("ERR", repr(e)[:150], flush=True); continue
            for r in recs:
                f.write(json.dumps(r) + "\n")
            kept += len(recs)
            for x, y in st.items():
                tot[x] = tot.get(x, 0) + y
            if k % 50 == 0:
                print(f"{k}/{len(futs)} kept={kept} {tot}", flush=True)
    print("DONE kept", kept, tot)
