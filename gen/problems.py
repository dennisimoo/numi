"""Problem types. Each generator picks random numbers and computes the TRUE answer in Python.
The teacher model only writes wording and steps; a sample is kept only if its steps, run through
calc.py, reproduce these answers."""
import math, random, re

R = random.Random()


def money(lo, hi, cents=True):
    v = R.uniform(lo, hi)
    return round(v, 2) if cents and R.random() < 0.6 else float(round(v))


def nice(lo, hi, step=1):
    return R.randrange(lo, hi + 1, step)


def dec(lo, hi, nd=1):
    return round(R.uniform(lo, hi), nd)


PCTS = [5, 10, 12, 15, 18, 20, 25, 30, 33, 35, 40, 50, 60, 65, 70, 75, 8, 7.5, 6, 2.5, 90]

CONVERSIONS = [  # (from, to, factor) value_in_to = value_in_from * factor
    ("km", "miles", 0.621371), ("miles", "km", 1.60934), ("kg", "pounds", 2.20462), ("pounds", "kg", 0.453592),
    ("meters", "feet", 3.28084), ("feet", "meters", 0.3048), ("inches", "cm", 2.54), ("cm", "inches", 1 / 2.54),
    ("liters", "gallons", 0.264172), ("gallons", "liters", 3.78541), ("hours", "minutes", 60), ("minutes", "seconds", 60),
    ("days", "hours", 24), ("weeks", "days", 7), ("km/h", "m/s", 1 / 3.6), ("m/s", "km/h", 3.6), ("mph", "km/h", 1.60934),
    ("ounces", "grams", 28.3495), ("cups", "ml", 236.588), ("km", "meters", 1000), ("meters", "cm", 100),
    ("grams", "kg", 0.001), ("ml", "liters", 0.001), ("yards", "meters", 0.9144), ("acres", "square meters", 4046.86),
]


def p_percent_of():
    p, x = R.choice(PCTS), nice(10, 2000)
    return dict(desc="find a percent of a number", facts=dict(percent=p, number=x), answers=[x * p / 100])


def p_discount():
    p, x = R.choice(PCTS[:16]), money(5, 400)
    return dict(desc="price after a percent discount (show the discount amount, then the new price)",
                facts=dict(price=x, percent_off=p), answers=[x * (1 - p / 100)])


def p_tip():
    p, x = R.choice([10, 12, 15, 18, 20, 22, 25]), money(8, 250)
    return dict(desc="restaurant tip and total bill", facts=dict(bill=x, tip_percent=p), answers=[x * p / 100, x * (1 + p / 100)])


def p_split():
    p, x, n = R.choice([15, 18, 20]), money(30, 400), nice(2, 8)
    return dict(desc="add a tip to a bill then split it evenly between people",
                facts=dict(bill=x, tip_percent=p, people=n), answers=[x * (1 + p / 100) / n])


def p_tax():
    p, x = R.choice([5, 6, 7, 7.5, 8, 8.25, 9, 10, 13, 15, 20]), money(3, 900)
    return dict(desc="price including sales tax", facts=dict(price=x, tax_percent=p), answers=[x * (1 + p / 100)])


def p_pct_change():
    a = nice(20, 900)
    b = round(a * R.uniform(0.4, 1.9))
    if b == a:
        b += 7
    return dict(desc="percent increase or decrease from an old value to a new value",
                facts=dict(old=a, new=b), answers=[(b - a) / a * 100])


def p_what_pct():
    total = nice(20, 500)
    part = nice(1, total)
    return dict(desc="what percent one number is of another (e.g. test score)", facts=dict(part=part, total=total),
                answers=[part / total * 100])


def p_simple_interest():
    P, r, t = nice(100, 20000, 50), R.choice([1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8]), nice(1, 15)
    return dict(desc="simple interest earned (I = P*r*t)", facts=dict(principal=P, rate_percent=r, years=t),
                answers=[P * r / 100 * t])


def p_compound():
    P, r, t = nice(100, 20000, 50), R.choice([1.5, 2, 3, 4, 5, 6, 7, 8]), nice(2, 30)
    return dict(desc="compound interest, compounded yearly: final amount A = P*(1+r)^t",
                facts=dict(principal=P, rate_percent=r, years=t), answers=[P * (1 + r / 100) ** t])


def p_convert():
    a, b, f = R.choice(CONVERSIONS)
    x = R.choice([nice(1, 500), dec(0.5, 100)])
    return dict(desc=f"unit conversion from {a} to {b} (use factor {f:.6g} {b} per {a})",
                facts=dict(value=x, from_unit=a, to_unit=b, factor=round(f, 6)), answers=[x * f])


def p_temp():
    if R.random() < 0.5:
        c = nice(-30, 120)
        return dict(desc="convert Celsius to Fahrenheit (F = C*9/5+32)", facts=dict(celsius=c), answers=[c * 9 / 5 + 32])
    f = nice(-20, 220)
    return dict(desc="convert Fahrenheit to Celsius (C = (F-32)*5/9)", facts=dict(fahrenheit=f), answers=[(f - 32) * 5 / 9])


def p_speed():
    d, t = nice(5, 900), R.choice([0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7.5, 8])
    u = R.choice([("km", "km/h"), ("miles", "mph")])
    return dict(desc="average speed = distance / time", facts=dict(distance=d, unit=u[0], hours=t), answers=[d / t])


def p_time():
    d, s = nice(10, 1000), nice(20, 130, 5)
    return dict(desc="travel time = distance / speed (give hours, optionally convert to minutes)",
                facts=dict(distance_km=d, speed_kmh=s), answers=[d / s])


def p_distance():
    s, t = nice(3, 120), R.choice([0.25, 0.5, 0.75, 1.5, 2, 3, 4.5])
    return dict(desc="distance = speed * time", facts=dict(speed_kmh=s, hours=t), answers=[s * t])


def p_rect():
    a, b = dec(1, 60, R.choice([0, 1])), dec(1, 60, R.choice([0, 1]))
    if R.random() < 0.5:
        return dict(desc="area of a rectangle", facts=dict(length=a, width=b), answers=[a * b])
    return dict(desc="perimeter of a rectangle", facts=dict(length=a, width=b), answers=[2 * (a + b)])


def p_triangle_area():
    b, h = nice(2, 50), nice(2, 50)
    return dict(desc="area of a triangle = base*height/2", facts=dict(base=b, height=h), answers=[b * h / 2])


def p_circle():
    r = R.choice([nice(1, 30), dec(0.5, 20)])
    k = R.choice(["area", "circumference", "area_from_diameter"])
    if k == "area":
        return dict(desc="area of a circle = pi*r^2 (use pi in the expression)", facts=dict(radius=r), answers=[math.pi * r * r])
    if k == "circumference":
        return dict(desc="circumference of a circle = 2*pi*r (use pi)", facts=dict(radius=r), answers=[2 * math.pi * r])
    return dict(desc="area of a circle given its diameter (radius = diameter/2, area = pi*r^2, use pi)",
                facts=dict(diameter=2 * r), answers=[math.pi * r * r])


def p_volume():
    k = R.choice(["box", "cylinder", "sphere", "cone"])
    if k == "box":
        a, b, c = nice(1, 40), nice(1, 40), nice(1, 40)
        return dict(desc="volume of a box", facts=dict(length=a, width=b, height=c), answers=[a * b * c])
    r, h = nice(1, 20), nice(1, 40)
    if k == "cylinder":
        return dict(desc="volume of a cylinder = pi*r^2*h (use pi)", facts=dict(radius=r, height=h), answers=[math.pi * r * r * h])
    if k == "cone":
        return dict(desc="volume of a cone = pi*r^2*h/3 (use pi)", facts=dict(radius=r, height=h), answers=[math.pi * r * r * h / 3])
    return dict(desc="volume of a sphere = 4/3*pi*r^3 (use pi)", facts=dict(radius=r), answers=[4 / 3 * math.pi * r ** 3])


def p_pythag():
    a, b = nice(2, 40), nice(2, 40)
    if R.random() < 0.6:
        return dict(desc="hypotenuse of a right triangle (c = sqrt(a^2+b^2))", facts=dict(leg_a=a, leg_b=b),
                    answers=[math.hypot(a, b)])
    c = max(a, b) + nice(1, 20)
    return dict(desc="missing leg of a right triangle (b = sqrt(c^2-a^2))", facts=dict(hypotenuse=c, leg=min(a, b)),
                answers=[math.sqrt(c * c - min(a, b) ** 2)])


def p_average():
    xs = [nice(0, 100) for _ in range(R.randint(3, 7))]
    return dict(desc="average (mean) of a list of numbers", facts=dict(numbers=xs), answers=[sum(xs) / len(xs)])


def p_linear():
    a = R.choice([n for n in range(-12, 13) if n not in (0, 1)])
    x = R.choice([nice(-20, 20), dec(-10, 10, 1)])
    b = nice(-50, 50)
    c = a * x + b
    c = round(c, 2)
    return dict(desc="solve a linear equation a*x + b = c step by step (subtract b, then divide by a)",
                facts=dict(equation=f"{a}x {'+' if b >= 0 else '-'} {abs(b)} = {c:g}"), answers=[(c - b) / a])


def p_linear2():
    a, cc = R.sample([n for n in range(-9, 10) if n != 0], 2)
    x = nice(-12, 12)
    b = nice(-30, 30)
    d = a * x + b - cc * x
    return dict(desc="solve a*x + b = c*x + d (move x terms to one side, numbers to the other, divide)",
                facts=dict(equation=re.sub(r"(?<![\d.])1x", "x", f"{a}x + {b} = {cc}x + {d}".replace("+ -", "- "))), answers=[x])


def p_quadratic():
    r1, r2 = nice(-12, 12), nice(-12, 12)
    a = R.choice([1, 1, 1, 2, -1, 3])
    b, c = -a * (r1 + r2), a * r1 * r2
    return dict(desc="solve a quadratic a*x^2 + b*x + c = 0 with the quadratic formula: discriminant D=b^2-4ac, "
                     "then x=(-b+sqrt(D))/(2a) and x=(-b-sqrt(D))/(2a)",
                facts=dict(a=a, b=b, c=c), answers=sorted({r1, r2}))


def p_proportion():
    a, b, c = nice(2, 12), dec(0.5, 6, 1), nice(1, 30)
    return dict(desc="scale a recipe or ratio: if a servings need b units, how much for c servings",
                facts=dict(servings=a, amount=b, new_servings=c), answers=[b / a * c])


def p_unit_price():
    p1, q1, p2, q2 = money(1, 20), nice(100, 1000, 50), money(1, 20), nice(100, 1000, 50)
    return dict(desc="compare unit prices of two packages (price per unit for each)",
                facts=dict(price_a=p1, size_a=q1, price_b=p2, size_b=q2), answers=[p1 / q1, p2 / q2])


def p_fraction():
    a, b, c, d = nice(1, 9), nice(2, 12), nice(1, 9), nice(2, 12)
    op = R.choice(["+", "-", "*", "/"])
    v = {"+": a / b + c / d, "-": a / b - c / d, "*": a / b * c / d, "/": (a / b) / (c / d)}[op]
    return dict(desc="fraction arithmetic, answer as a decimal", facts=dict(expression=f"{a}/{b} {op} {c}/{d}"), answers=[v])


def p_power_root():
    k = R.choice(["sq", "cube", "pow", "sqrt", "cbrt"])
    if k == "sq":
        x = nice(2, 99); return dict(desc="square of a number", facts=dict(number=x), answers=[x * x])
    if k == "cube":
        x = nice(2, 30); return dict(desc="cube of a number", facts=dict(number=x), answers=[x ** 3])
    if k == "pow":
        x, n = nice(2, 9), nice(2, 10); return dict(desc="a number to a power", facts=dict(base=x, exponent=n), answers=[x ** n])
    if k == "sqrt":
        x = R.choice([nice(2, 30) ** 2, nice(2, 999)])
        return dict(desc="square root (use sqrt)", facts=dict(number=x), answers=[math.sqrt(x)])
    x = nice(2, 20) ** 3
    return dict(desc="cube root (write it as number^(1/3))", facts=dict(number=x), answers=[round(x ** (1 / 3))])


def p_arith():
    k = R.random()
    if k < 0.3:
        a, b = nice(11, 999), nice(11, 999); op = R.choice(["*", "+", "-"])
    elif k < 0.6:
        a, b = nice(100, 99999), nice(2, 99); op = R.choice(["*", "/"])
    else:
        a, b = dec(0.1, 500, 2), dec(0.1, 99, 2); op = R.choice(["*", "/", "+", "-"])
    v = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[op]
    return dict(desc="plain arithmetic", facts=dict(expression=f"{a:g} {op} {b:g}"), answers=[v])


def p_trig():
    ang = R.choice([10, 15, 20, 25, 30, 35, 40, 45, 50, 53, 60, 65, 70, 75, 80])
    h = nice(2, 50)
    k = R.choice(["opp", "adj", "angle"])
    if k == "opp":
        return dict(desc="right triangle: side opposite an angle = hypotenuse*sin(angle) (degrees)",
                    facts=dict(angle_deg=ang, hypotenuse=h), answers=[h * math.sin(math.radians(ang))])
    if k == "adj":
        return dict(desc="right triangle: side adjacent to an angle = hypotenuse*cos(angle) (degrees)",
                    facts=dict(angle_deg=ang, hypotenuse=h), answers=[h * math.cos(math.radians(ang))])
    o, a = nice(1, 30), nice(1, 30)
    return dict(desc="right triangle: find the angle from opposite and adjacent sides, angle = atan(opp/adj) in degrees",
                facts=dict(opposite=o, adjacent=a), answers=[math.degrees(math.atan(o / a))])


def p_slope():
    x1, y1, x2, y2 = nice(-10, 10), nice(-10, 10), nice(-10, 10), nice(-10, 10)
    if x1 == x2:
        x2 += 3
    return dict(desc="slope of the line through two points, m = (y2-y1)/(x2-x1)",
                facts=dict(point1=(x1, y1), point2=(x2, y2)), answers=[(y2 - y1) / (x2 - x1)])


def p_physics():
    k = R.choice(["F", "KE", "W", "rho", "ohm", "P", "acc"])
    if k == "F":
        m, a = nice(1, 200), dec(0.5, 15); return dict(desc="force F = m*a", facts=dict(mass_kg=m, accel=a), answers=[m * a])
    if k == "KE":
        m, v = nice(1, 2000), nice(1, 40); return dict(desc="kinetic energy KE = 0.5*m*v^2 (joules)", facts=dict(mass_kg=m, speed_ms=v), answers=[0.5 * m * v * v])
    if k == "W":
        m = nice(1, 150); return dict(desc="weight on Earth W = m*9.8 (newtons)", facts=dict(mass_kg=m), answers=[m * 9.8])
    if k == "rho":
        m, v = nice(10, 5000), nice(1, 500); return dict(desc="density = mass / volume", facts=dict(mass_g=m, volume_cm3=v), answers=[m / v])
    if k == "ohm":
        i, r = dec(0.1, 10), nice(1, 1000); return dict(desc="Ohm's law voltage V = I*R", facts=dict(current_A=i, resistance_ohm=r), answers=[i * r])
    if k == "P":
        w, t = nice(10, 5000), nice(1, 120); return dict(desc="power P = work / time (watts)", facts=dict(work_J=w, time_s=t), answers=[w / t])
    v0, v1, t = nice(0, 30), nice(0, 60), nice(1, 20)
    return dict(desc="acceleration a = (v_final - v_start) / time", facts=dict(v_start=v0, v_final=v1, time_s=t), answers=[(v1 - v0) / t])


def p_age_time():
    k = R.random()
    if k < 0.5:
        b, y = nice(1940, 2020), 2026
        return dict(desc="how old someone is (current year 2026 minus birth year)", facts=dict(birth_year=b, year=y), answers=[y - b])
    h, m = nice(1, 12), nice(0, 59)
    return dict(desc="convert hours and minutes into total minutes", facts=dict(hours=h, minutes=m), answers=[h * 60 + m])


def p_savings():
    goal, per = nice(100, 5000, 10), nice(5, 300, 5)
    return dict(desc="how many weeks to save up for a goal (goal / amount per week)", facts=dict(goal=goal, per_week=per),
                answers=[goal / per])


def p_gpa():
    xs = [R.choice([4, 3.7, 3.3, 3, 2.7, 2.3, 2, 1]) for _ in range(R.randint(3, 6))]
    return dict(desc="grade point average of these course grades (mean)", facts=dict(grades=xs), answers=[sum(xs) / len(xs)])


TYPES = {  # name: (generator, weight)
    "percent_of": (p_percent_of, 4), "discount": (p_discount, 4), "tip": (p_tip, 4), "split": (p_split, 2),
    "tax": (p_tax, 3), "pct_change": (p_pct_change, 2), "what_pct": (p_what_pct, 3), "simple_interest": (p_simple_interest, 2),
    "compound": (p_compound, 2), "convert": (p_convert, 5), "temp": (p_temp, 2), "speed": (p_speed, 3), "time": (p_time, 2),
    "distance": (p_distance, 2), "rect": (p_rect, 3), "triangle_area": (p_triangle_area, 2), "circle": (p_circle, 3),
    "volume": (p_volume, 3), "pythag": (p_pythag, 3), "average": (p_average, 3), "linear": (p_linear, 5),
    "linear2": (p_linear2, 3), "quadratic": (p_quadratic, 3), "proportion": (p_proportion, 2), "unit_price": (p_unit_price, 1),
    "fraction": (p_fraction, 2), "power_root": (p_power_root, 3), "arith": (p_arith, 5), "trig": (p_trig, 3),
    "slope": (p_slope, 2), "physics": (p_physics, 3), "age_time": (p_age_time, 1), "savings": (p_savings, 1), "gpa": (p_gpa, 1),
}

STYLES = [  # (style instruction, weight) -- calculator keypad input is slow, so terse inputs dominate
    ("keypad terse: 2-6 words, no punctuation, like 'tip 18% 54.20' or '3x+5=20' or 'km to mi 42'", 30),
    ("casual lowercase question, maybe a small typo", 20),
    ("short command, e.g. 'find the area of...' or 'calc ...'", 12),
    ("polite full sentence", 10),
    ("tiny word problem with a person and a situation (2 sentences max)", 15),
    ("homework style, like a textbook question", 8),
    ("text-message slang (u, ur, pls, whats)", 5),
]


def sample_problem(rng=None):
    global R
    if rng is not None:
        R = rng
    names = list(TYPES)
    name = R.choices(names, weights=[TYPES[n][1] for n in names])[0]
    p = TYPES[name][0]()
    p["type"] = name
    p["style"] = R.choices([s for s, _ in STYLES], weights=[w for _, w in STYLES])[0]
    return p


if __name__ == "__main__":
    rng = random.Random(0)
    for _ in range(8):
        print(sample_problem(rng))
