"""The calculator tool. This exact grammar and output format is re-implemented in C on the device,
so keep it small: numbers, + - * / ^, parentheses, unary minus, pi, e, and the functions below.
Trig functions work in degrees (that is what students type on a calculator)."""
import math, re

FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "floor": math.floor, "ceil": math.ceil, "round": lambda x: math.floor(x + 0.5), "ln": math.log, "log": math.log10,
    "sin": lambda x: math.sin(math.radians(x)), "cos": lambda x: math.cos(math.radians(x)),
    "tan": lambda x: math.tan(math.radians(x)),
    "asin": lambda x: math.degrees(math.asin(x)), "acos": lambda x: math.degrees(math.acos(x)),
    "atan": lambda x: math.degrees(math.atan(x)),
}
CONSTS = {"pi": math.pi, "e": math.e}
TOKEN = re.compile(r"\s*(?:(\d+\.?\d*|\.\d+)|([a-z]+)|(.))")


class CalcError(Exception):
    pass


def evaluate(src: str) -> float:
    """Recursive-descent parser: expr := term (('+'|'-') term)* ; term := unary (('*'|'/') unary)* ;
    unary := '-' unary | power ; power := atom ('^' unary)? ; atom := num | const | func '(' expr ')' | '(' expr ')'"""
    toks = []
    for num, name, op in TOKEN.findall(src.strip()):
        if num:
            toks.append(("n", float(num)))
        elif name:
            toks.append(("id", name))
        elif op.strip():
            toks.append(("op", op))
    toks.append(("end", None))
    i = 0

    def peek():
        return toks[i]

    def take(kind=None, val=None):
        nonlocal i
        t = toks[i]
        if (kind and t[0] != kind) or (val and t[1] != val):
            raise CalcError(f"expected {val or kind}, got {t}")
        i += 1
        return t

    def expr():
        v = term()
        while peek() in (("op", "+"), ("op", "-")):
            v = v + term() if take()[1] == "+" else v - term()
        return v

    def term():
        v = unary()
        while peek() in (("op", "*"), ("op", "/")):
            op = take()[1]
            r = unary()
            if op == "/" and r == 0:
                raise CalcError("division by zero")
            v = v * r if op == "*" else v / r
        return v

    def unary():
        if peek() == ("op", "-"):
            take()
            return -unary()
        return power()

    def power():
        b = atom()
        if peek() == ("op", "^"):
            take()
            return b ** unary()
        return b

    def atom():
        t = peek()
        if t[0] == "n":
            return take()[1]
        if t[0] == "id":
            name = take()[1]
            if name in CONSTS:
                return CONSTS[name]
            if name in FUNCS:
                take("op", "(")
                v = expr()
                take("op", ")")
                return FUNCS[name](v)
            raise CalcError(f"unknown name {name}")
        if t == ("op", "("):
            take()
            v = expr()
            take("op", ")")
            return v
        raise CalcError(f"unexpected {t}")

    try:
        v = expr()
        take("end")
    except (ValueError, OverflowError, ZeroDivisionError, TypeError) as ex:
        raise CalcError(str(ex))
    if isinstance(v, complex) or math.isnan(v) or math.isinf(v):
        raise CalcError("not a real number")
    return float(v)


def fmt(v: float) -> str:
    """What the calculator prints inside <res>: integers plainly, otherwise 6 significant digits."""
    if abs(v) < 1e-12:
        return "0"
    if abs(v - round(v)) < 1e-9 * max(1, abs(v)) and abs(v) < 1e12:
        return str(int(round(v)))
    s = f"{v:.6g}"
    if "e" in s:
        m, ex = s.split("e")
        return f"{m}*10^{int(ex)}"
    return s


def run(src: str) -> str:
    try:
        return fmt(evaluate(src))
    except CalcError:
        return "error"


if __name__ == "__main__":
    for s in ["2+3*4", "2^10", "-3^2", "sqrt(144)", "sin(30)", "45*0.2", "26*1.60934", "pi*4^2*10",
              "(82+91+77+90)/4", "1/3", "1/0", "5*(3", "atan(1)", "123456789*1000", "0.000012345*2"]:
        print(f"{s:20} -> {run(s)}")
