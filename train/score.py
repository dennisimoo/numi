"""Answer checking shared by Python and C evals: the reference's final answers are the numbers in its
closing sentence that came from a tool result; a reply is right if all of them appear in its closing sentence."""
import re
NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def _nums(s):
    return [float(x.replace(",", "")) for x in NUM.findall(s)]


def _close(a, b):
    return abs(a - b) <= max(0.006, 1e-3 * abs(b))


def ref_answers(ref):
    results = [float(r) for r in re.findall(r"<res>(-?[\d.]+)</res>", ref) if re.fullmatch(r"-?\d+(\.\d+)?", r)]
    tail = ref.split("</res>")[-1]
    ans = [n for n in _nums(tail) if any(_close(n, r) for r in results)]
    return ans or _nums(tail)[-1:]


def correct(ref, got_tail):
    want = ref_answers(ref)
    have = _nums(got_tail)
    return bool(want) and all(any(_close(h, w) for h in have) for w in want)
