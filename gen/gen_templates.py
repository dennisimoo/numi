"""Free, unlimited template data (no API): drills exact number copying into tool calls.
Mixed into training alongside the teacher-written data, which provides the varied language."""
import sys, json, random, argparse, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from calc import fmt, evaluate

R = random.Random()


def num(kind=None):
    k = kind or R.choice(["int", "int", "big", "dec", "dec", "small"])
    if k == "int":
        return str(R.randint(2, 999))
    if k == "big":
        return str(R.randint(1000, 99999))
    if k == "small":
        return str(R.randint(2, 12))
    return f"{R.uniform(0.1, 500):.{R.choice([1, 2])}f}"


def c(expr):
    return f"<calc>{expr}<res>{fmt(evaluate(expr))}</res>"


def v(expr):
    return fmt(evaluate(expr))


def t_arith():
    a, b = num(), num()
    op, words = R.choice([("*", ["times", "x", "*", "multiplied by"]), ("+", ["plus", "+", "and"]),
                          ("-", ["minus", "-", "take away"]), ("/", ["divided by", "/", "over"])])
    w = R.choice(words)
    q = R.choice([f"{a}{op}{b}", f"{a} {op} {b}", f"{a} {w} {b}", f"what is {a} {w} {b}", f"whats {a} {w} {b}",
                  f"calc {a}{op}{b}", f"{a} {w} {b}?", f"how much is {a} {w} {b}"])
    lead = {"*": "Multiply them.", "+": "Add them up.", "-": "Subtract.", "/": "Divide."}[op]
    e = f"{a}{op}{b}"
    if op == "/" and float(b) == 0:
        return None
    return q, f"{lead} {c(e)} {R.choice(['That is', 'The answer is', 'It equals', 'You get'])} {v(e)}."


def t_percent():
    p, x = R.choice(["5", "10", "15", "18", "20", "25", "30", "40", "50", "75", "12.5", "8"]), num(R.choice(["int", "dec"]))
    q = R.choice([f"{p}% of {x}", f"what is {p}% of {x}", f"{p} percent of {x}", f"calc {p}% of {x}"])
    e = f"{x}*{p}/100"
    return q, f"{p}% means {p} out of 100. {c(e)} So {p}% of {x} is {v(e)}."


def t_tip():
    p, x = R.choice(["10", "15", "18", "20", "22", "25"]), f"{R.uniform(5, 200):.2f}"
    q = R.choice([f"tip {p}% {x}", f"tip {p}% on {x}", f"{p}% tip on ${x}", f"how much tip {p}% of {x}"])
    e1 = f"{x}*{p}/100"; t = v(e1); e2 = f"{x}+{t}"
    return q, (f"Multiply the bill by {p}/100. {c(e1)} Add it to the bill. {c(e2)} "
               f"Tip ${float(t):.2f}, total ${float(v(e2)):.2f}.")


def t_discount():
    p, x = R.choice(["10", "15", "20", "25", "30", "40", "50", "60", "70"]), num(R.choice(["int", "dec"]))
    q = R.choice([f"{p}% off {x}", f"{x} with {p}% off", f"discount {p}% on {x}", f"sale {p}% off ${x}"])
    e = f"{x}*(1-{p}/100)"
    return q, f"Paying {100 - int(float(p))}% of the price. {c(e)} The sale price is {float(v(e)):.2f}."


def t_square_root():
    if R.random() < 0.5:
        x = str(R.randint(2, 99))
        q = R.choice([f"{x} squared", f"{x}^2", f"square of {x}", f"{x} to the power 2"])
        return q, f"Multiply {x} by itself. {c(f'{x}^2')} So {x}^2 = {v(f'{x}^2')}."
    x = str(R.choice([R.randint(2, 40) ** 2, R.randint(2, 999)]))
    q = R.choice([f"sqrt {x}", f"sqrt({x})", f"square root of {x}", f"root {x}"])
    return q, f"Take the square root. {c(f'sqrt({x})')} The square root of {x} is {v(f'sqrt({x})')}."


def t_linear():
    a = R.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, -2, -3, -4, -5])
    x = R.randint(-20, 20)
    b = R.randint(-40, 40)
    cc = a * x + b
    sign = "+" if b >= 0 else "-"
    eq = f"{a}x{sign}{abs(b)}={cc}"
    q = R.choice([eq, f"solve {eq}", f"{a}x {sign} {abs(b)} = {cc}", f"find x {eq}"])
    e1 = f"{cc}-({b})" if b < 0 else f"{cc}-{b}"
    r1 = v(e1)
    e2 = f"{r1}/({a})" if a < 0 else f"{r1}/{a}"
    return q, (f"Move {b} to the other side. {c(e1)} Now divide by {a}. {c(e2)} So x = {v(e2)}.")


def t_circle():
    r = num(R.choice(["small", "int", "dec"]))
    if R.random() < 0.5:
        q = R.choice([f"area circle r {r}", f"area of a circle radius {r}", f"circle area r={r}"])
        return q, f"Area is pi times r squared. {c(f'pi*{r}^2')} The area is about {float(v(f'pi*{r}^2')):.2f}."
    q = R.choice([f"circumference r {r}", f"circumference of circle radius {r}"])
    return q, f"Circumference is 2 pi r. {c(f'2*pi*{r}')} It is about {float(v(f'2*pi*{r}')):.2f}."


def t_average():
    xs = [str(R.randint(0, 100)) for _ in range(R.randint(2, 6))]
    q = R.choice(["average " + " ".join(xs), "mean of " + ", ".join(xs), "avg " + " ".join(xs)])
    e = f"({'+'.join(xs)})/{len(xs)}"
    return q, f"Add them and divide by {len(xs)}. {c(e)} The average is {v(e)}."


def t_convert():
    pairs = [("km", "miles", "0.621371"), ("miles", "km", "1.60934"), ("kg", "lb", "2.20462"), ("lb", "kg", "0.453592"),
             ("m", "ft", "3.28084"), ("ft", "m", "0.3048"), ("in", "cm", "2.54"), ("hours", "minutes", "60")]
    a, b, f = R.choice(pairs)
    x = num(R.choice(["int", "dec", "small"]))
    q = R.choice([f"{x} {a} to {b}", f"convert {x} {a} to {b}", f"{x}{a} in {b}", f"how many {b} is {x} {a}"])
    e = f"{x}*{f}"
    return q, f"1 {a} is {f} {b}. {c(e)} That is {v(e)} {b}."


def t_quadratic():
    r1, r2 = R.randint(-9, 9), R.randint(-9, 9)
    b, cc = -(r1 + r2), r1 * r2
    eq = f"x^2{'+' if b >= 0 else '-'}{abs(b)}x{'+' if cc >= 0 else '-'}{abs(cc)}=0"
    q = R.choice([eq, f"solve {eq}"])
    d = f"({b})^2-4*1*({cc})"
    dv = v(d)
    e1, e2 = f"(-({b})+sqrt({dv}))/2", f"(-({b})-sqrt({dv}))/2"
    return q, (f"Discriminant b^2-4ac. {c(d)} Then x = (-b + sqrt(D))/2a {c(e1)} and x = (-b - sqrt(D))/2a {c(e2)} "
               f"So x = {v(e1)} or x = {v(e2)}.")


def t_what_pct():
    total = R.randint(10, 999); part = R.randint(1, total)
    q = R.choice([f"{part} is what percent of {total}", f"{part} out of {total} as a percent", f"got {part} out of {total} percent?",
                  f"what percent is {part} of {total}"])
    e = f"{part}/{total}*100"
    return q, f"Divide {part} by {total} and multiply by 100. {c(e)} {part} is {float(v(e)):.2f}% of {total}."


def t_percent_small():
    p = R.choice(["1", "2", "3", "4", "5", "6", "7", "8", "9", "0.5", "1.5", "2.5", "3.5"]); x = num(R.choice(["int", "big", "dec"]))
    q = R.choice([f"{p}% of {x}", f"what is {p}% of {x}", f"{p} percent of {x}"])
    e = f"{x}*{p}/100"
    return q, f"{p}% is {p}/100. {c(e)} So {p}% of {x} is {v(e)}."


def t_average_long():
    k = R.randint(5, 8); xs = [str(R.randint(0, 100)) for _ in range(k)]
    q = R.choice(["average of " + ", ".join(xs), "mean " + " ".join(xs), "my scores are " + " ".join(xs) + " average?"])
    e1 = "+".join(xs); s = v(e1); e2 = f"{s}/{k}"
    return q, f"Add all {k} numbers. {c(e1)} Divide by {k}, the count. {c(e2)} The average is {v(e2)}."


def t_linear2():
    a, b2 = R.sample([n for n in range(-9, 10) if n not in (0,)], 2)
    x = R.randint(-12, 12); b = R.randint(-30, 30); d = a * x + b - b2 * x
    sg = lambda n: f"+{n}" if n >= 0 else f"-{abs(n)}"
    eq = f"{a}x{sg(b)}={b2}x{sg(d)}"
    q = R.choice([eq, f"solve {eq}"])
    e1 = f"{a}-({b2})" if b2 < 0 else f"{a}-{b2}"; k = v(e1)
    e2 = f"{d}-({b})" if b < 0 else f"{d}-{b}"; r = v(e2)
    e3 = f"{r}/({k})" if k.startswith("-") else f"{r}/{k}"
    return q, (f"Move the x terms left: {a} minus {b2}. {c(e1)} Move the numbers right: {d} minus {b}. {c(e2)} "
               f"Divide. {c(e3)} So x = {v(e3)}.")


def t_pythag():
    a, b = R.randint(2, 60), R.randint(2, 60)
    if R.random() < 0.5:
        q = R.choice([f"hypotenuse {a} {b}", f"legs {a} and {b}, hypotenuse?", f"right triangle legs {a} {b}"])
        e = f"sqrt({a}^2+{b}^2)"
        return q, f"Hypotenuse: add the squares of the legs, then square root. {c(e)} It is about {float(v(e)):.2f}."
    h = max(a, b) + R.randint(1, 30); l = min(a, b)
    q = R.choice([f"hypotenuse {h} leg {l}, other leg?", f"ladder {h} ft, base {l} ft from wall, how high", f"missing leg c={h} a={l}"])
    e = f"sqrt({h}^2-{l}^2)"
    return q, f"Missing leg: subtract the squares, then square root. {c(e)} It is about {float(v(e)):.2f}."


def t_slope():
    x1, y1, x2, y2 = (R.randint(-12, 12) for _ in range(4))
    if x1 == x2: x2 += 2
    q = R.choice([f"slope ({x1},{y1}) ({x2},{y2})", f"slope through ({x1}, {y1}) and ({x2}, {y2})"])
    e = f"({y2}-({y1}))/({x2}-({x1}))"
    return q, f"Slope is rise over run: (y2-y1)/(x2-x1). {c(e)} The slope is {v(e)}."


def t_physics():
    k = R.random()
    if k < 0.34:
        m, s = R.randint(1, 2000), R.randint(1, 60)
        q = R.choice([f"kinetic energy {m} kg {s} m/s", f"KE mass {m} speed {s}"])
        e = f"0.5*{m}*{s}^2"; return q, f"KE = 1/2 m v^2. {c(e)} The kinetic energy is {v(e)} J."
    if k < 0.67:
        d, sp = R.randint(5, 900), R.randint(5, 130)
        q = R.choice([f"travel time {d} km at {sp} km/h", f"how long {d} km at {sp} km/h"])
        e = f"{d}/{sp}"; return q, f"Time = distance / speed. {c(e)} It takes {v(e)} hours."
    v0, v1, t = R.randint(0, 40), R.randint(0, 80), R.randint(1, 30)
    q = R.choice([f"acceleration from {v0} to {v1} m/s in {t} s", f"accel v0={v0} v={v1} t={t}"])
    e = f"({v1}-{v0})/{t}"; return q, f"a = (v - v0) / t. {c(e)} The acceleration is {v(e)} m/s^2."


def t_savings():
    goal, per = R.randint(50, 5000), R.randint(5, 300)
    q = R.choice([f"save {per} a week, goal {goal}, how many weeks", f"if i save {per} a week how long to get {goal}",
                  f"weeks to save {goal} at {per} per week"])
    e = f"{goal}/{per}"
    return q, f"Divide the goal by the amount per week. {c(e)} It takes about {v(e)} weeks."


def t_direct_fn():
    k = R.choice(["sin", "cos", "tan", "log", "ln", "sqrt", "cbrt", "pow"])
    if k in ("sin", "cos", "tan"):
        a = str(R.choice([0, 15, 30, 45, 60, 75, 90, 120, 135, 150, 180, R.randint(1, 89)]))
        if k == "tan" and a == "90": a = "60"
        q = R.choice([f"{k} {a}", f"{k}({a})", f"{k} of {a} degrees", f"what is {k} {a}"])
        return q, f"Using degrees. {c(f'{k}({a})')} {k}({a}) = {v(f'{k}({a})')}."
    if k in ("log", "ln"):
        x = str(R.choice([10, 100, 1000, 10000, 2, 5, 50, R.randint(2, 9999)]))
        q = R.choice([f"{k} {x}", f"{k}({x})", f"{k} of {x}"])
        nm = "log base 10" if k == "log" else "natural log"
        return q, f"That is the {nm}. {c(f'{k}({x})')} {k}({x}) = {v(f'{k}({x})')}."
    if k == "sqrt":
        x = str(R.randint(2, 9999))
        return R.choice([f"sqrt {x}", f"root of {x}"]), f"Take the square root. {c(f'sqrt({x})')} It is {v(f'sqrt({x})')}."
    if k == "cbrt":
        x = str(R.choice([R.randint(2, 12) ** 3, R.randint(2, 999)]))
        return R.choice([f"cube root {x}", f"cube root of {x}"]), f"Cube root is the power 1/3. {c(f'{x}^(1/3)')} It is {v(f'{x}^(1/3)')}."
    b, e = R.randint(2, 12), R.randint(2, 10)
    return R.choice([f"{b}^{e}", f"{b} to the power of {e}", f"{b} to the {e}"]), f"Raise {b} to the power {e}. {c(f'{b}^{e}')} That is {v(f'{b}^{e}')}."


def t_half_double():
    x = num(R.choice(["int", "dec", "big"]))
    k, f, w = R.choice([("half", "/2", "Divide by 2."), ("double", "*2", "Multiply by 2."), ("triple", "*3", "Multiply by 3."),
                        ("a third of", "/3", "Divide by 3."), ("a quarter of", "/4", "Divide by 4."), ("twice", "*2", "Multiply by 2.")])
    q = R.choice([f"{k} {x}", f"{k} of {x}", f"what is {k} {x}"]).replace("of of", "of")
    return q, f"{w} {c(x + f)} That is {v(x + f)}."


def t_afford():
    price, money = round(R.uniform(0.5, 60), R.choice([0, 2])), R.randint(5, 500)
    p = f"{price:g}"
    if R.random() < 0.5:
        q = R.choice([f"i have {money}, items cost {p} each, how many can i buy", f"how many {p} dollar items with {money} dollars"])
        e = f"floor({money}/{p})"
        return q, f"Divide your money by the price and round down. {c(e)} You can buy {v(e)}."
    n, cap = R.randint(10, 500), R.randint(2, 60)
    q = R.choice([f"{n} people, {cap} per bus, how many buses", f"how many boxes for {n} items if {cap} fit in a box"])
    e = f"ceil({n}/{cap})"
    return q, f"Divide and round up so everyone fits. {c(e)} You need {v(e)}."


def t_minutes_speed():
    s, m = R.randint(2, 120), R.choice([10, 15, 20, 30, 40, 45, 50, 75, 90, 100, 120, 150])
    q = R.choice([f"{s} km/h for {m} minutes how far", f"walking {s} km/h for {m} min distance", f"drive {s} km/h {m} minutes"])
    e = f"{s}*{m}/60"
    return q, f"Turn minutes into hours by dividing by 60, then multiply by speed. {c(e)} You go {v(e)} km."


def t_units_time():
    k = R.choice([("seconds in a day", "24*60*60"), ("seconds in an hour", "60*60"), ("minutes in a day", "24*60"),
                  ("hours in a week", "7*24"), ("minutes in a week", "7*24*60"), ("seconds in a week", "7*24*60*60"),
                  ("hours in a year", "365*24"), ("days in 10 years", "10*365")])
    return R.choice([f"how many {k[0]}", f"{k[0]}?"]), f"Multiply the units together. {c(k[1])} There are {v(k[1])} {k[0]}."


ITEMS = ["shirt", "pencil", "ticket", "book", "can", "apple", "game", "notebook", "candy bar", "sticker", "pizza", "toy"]


def t_rate_order():
    it = R.choice(ITEMS); k = R.randint(2, 24); P = round(R.uniform(1, 90), R.choice([0, 2])); p = f"{P:g}"
    r = R.random()
    if r < 0.3:  # unit price, count and price in either order
        q = R.choice([f"a {k} pack of {it}s costs {p}, price per {it}", f"{k} {it}s cost {p}, how much is one",
                      f"{p} for {k} {it}s, price each", f"price per {it} if {k} cost {p}"])
        e = f"{p}/{k}"
        return q, f"Price per item = total price / number of items, so {p} divided by {k}. {c(e)} One {it} costs ${float(v(e)):.2f}."
    if r < 0.6:  # scale: k items cost P, how much for n
        n = R.randint(2, 40)
        q = R.choice([f"if {k} {it}s cost {p} how much do {n} cost", f"{k} {it}s are {p}, what about {n}", f"{n} {it}s if {k} cost {p}"])
        e = f"{p}/{k}*{n}"
        return q, f"Find the price of one ({p} / {k}), then multiply by {n}. {c(e)} {n} {it}s cost ${float(v(e)):.2f}."
    M = R.randint(10, 500); price = R.randint(2, 60)
    q = R.choice([f"a {it} costs {price} and i have {M}, how many can i buy", f"i have {M} and a {it} is {price}, how many",
                  f"{it}s are {price} each, i have {M}, how many can i get", f"how many {it}s at {price} can i buy with {M}"])
    e = f"floor({M}/{price})"
    return q, f"Divide your money ({M}) by the price ({price}) and round down. {c(e)} You can buy {v(e)}."


def t_fit():
    a, unit = R.choice([(45, "minute"), (30, "minute"), (20, "minute"), (50, "minute"), (90, "minute")])
    h = R.randint(2, 12)
    q = R.choice([f"how many {a} {unit} lessons fit in {h} hours", f"{a} min classes in {h} hours, how many", f"how many {a} minute games in {h} hours"])
    e = f"floor({h}*60/{a})"
    return q, f"Turn {h} hours into minutes ({h}*60), divide by {a} and round down. {c(e)} {v(e)} fit."


def t_area_sq():
    s = R.randint(2, 50); q = R.choice([f"area of a square side {s}", f"square with side {s} area", f"a room is {s} m by {s} m, area"])
    return q, f"Area of a square = side times side. {c(f'{s}^2')} The area is {v(f'{s}^2')}."


def t_room():
    a, b = R.randint(2, 15), R.randint(2, 15)
    q = R.choice([f"a room is {a} m by {b} m, how much carpet do i need", f"floor {a} by {b} meters, how much tile", f"carpet for {a}m x {b}m room"])
    return q, f"Carpet covers the area: length times width. {c(f'{a}*{b}')} You need {v(f'{a}*{b}')} square meters."


def t_per100():
    r, d = R.choice([4, 5, 6, 7, 8, 9, 10, 12]), R.randint(50, 900)
    q = R.choice([f"a car uses {r} liters per 100 km, how much for {d} km", f"{r} L/100km, fuel for {d} km"])
    e = f"{r}*{d}/100"
    return q, f"Fuel = rate per 100 km times distance / 100. {c(e)} You need {v(e)} liters."


def t_drain():
    b, r = R.choice([20, 30, 40, 50, 60, 80, 100]), R.choice([2, 4, 5, 8, 10, 20])
    q = R.choice([f"my phone is at {b}% and loses {r}% an hour, how many hours until dead", f"battery {b}% drains {r}% per hour, how long"])
    return q, f"Divide the battery left by the drain per hour. {c(f'{b}/{r}')} It lasts {v(f'{b}/{r}')} hours."


def t_fraction_left():
    n = R.choice([4, 6, 8, 10, 12, 16]); k = R.randint(1, n - 1)
    thing = R.choice(["pizza", "cake", "pie", "chocolate bar"])
    q = R.choice([f"a {thing} has {n} slices and i eat {k}, what fraction is left", f"{k} of {n} slices eaten, fraction left"])
    e = f"({n}-{k})/{n}"
    return q, f"Slices left over total slices: ({n}-{k})/{n}. {c(e)} That is {v(e)} of the {thing}, or {n - k}/{n}."


GENS = [(t_arith, 30), (t_percent, 10), (t_tip, 8), (t_discount, 8), (t_square_root, 8), (t_linear, 12),
        (t_circle, 6), (t_average, 8), (t_convert, 8), (t_quadratic, 4), (t_what_pct, 6), (t_percent_small, 5), (t_average_long, 6), (t_linear2, 8), (t_pythag, 6), (t_slope, 4), (t_physics, 6), (t_savings, 3), (t_direct_fn, 8), (t_half_double, 5), (t_afford, 5), (t_minutes_speed, 4), (t_units_time, 2), (t_rate_order, 10), (t_fit, 3), (t_area_sq, 2), (t_room, 2), (t_per100, 2), (t_drain, 2), (t_fraction_left, 2)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300000)
    ap.add_argument("--out", default=str(pathlib.Path(__file__).parent.parent / "data" / "templates.jsonl"))
    a = ap.parse_args()
    R.seed(1234)
    fns, ws = zip(*GENS)
    with open(a.out, "w") as f:
        k = 0
        while k < a.n:
            fn = R.choices(fns, ws)[0]
            try:
                r = fn()
            except Exception:
                continue
            if r is None or "error" in r[1]:
                continue
            f.write(json.dumps({"type": "tmpl_" + fn.__name__[2:], "user": r[0], "assistant": r[1]}) + "\n")
            k += 1
    print("wrote", a.n)
