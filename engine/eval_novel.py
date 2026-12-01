"""Generalization check: everyday questions in wording never used in training, with known answers."""
import sys, json, re, subprocess, pathlib
HERE = pathlib.Path(__file__).parent
items = json.load(open(HERE / (sys.argv[2] if len(sys.argv) > 2 and sys.argv[2].endswith(".json") else "novel_test.json")))
out = subprocess.run([str(HERE / "host_test"), sys.argv[1]] + [q for q, _ in items], capture_output=True, text=True).stdout
answers = re.findall(r"^A: (.*?)\n   \(", out, flags=re.M | re.S)
ok = 0
for (q, want), a in zip(items, answers):
    tail = a.split("] ")[-1]
    have = [float(x.replace(",", "")) for x in re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", tail)]
    good = any(abs(h - want) <= max(0.011, 1e-3 * abs(want)) for h in have)
    ok += good
    if "-v" in sys.argv:
        print(("OK  " if good else "BAD ") + q + "  ->  " + a.strip()[:140])
print(f"novel everyday questions: {ok}/{len(items)} = {ok/len(items):.0%}")
