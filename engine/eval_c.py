"""Score the C engine (4-bit, exactly what runs on the calculator) on held-out math questions."""
import sys, json, re, subprocess, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / 'train'))
from score import correct
blob, val = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 300
HERE = pathlib.Path(__file__).parent
NUM = re.compile(r"-?\d+(?:\.\d+)?")


def final_numbers(text, sep):
    tail = text.split(sep)[-1]
    return sorted(round(float(x), 2) for x in NUM.findall(tail.replace(",", "")))


items = [t for t in json.load(open(val)) if len(t) == 1 and "<calc>" in t[0]["assistant"]][:n]
prompts = [t[0]["user"].replace("\n", " ") for t in items]
out = subprocess.run([str(HERE / "host_test"), blob] + prompts, capture_output=True, text=True).stdout
answers = re.findall(r"^A: (.*?)\n   \(", out, flags=re.M | re.S)
ok = 0
for t, a in zip(items, answers):
    ok += correct(t[0]["assistant"], a.split("] ")[-1])
print(f"C engine Q4: final answer exact {ok}/{len(items)} = {ok/len(items):.1%}")
