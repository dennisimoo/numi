"""Non-tool data: short explanations (Luna), personality chat + "I only know math" deflections (DeepSeek).
Every request gets a distinct seed topic + style so outputs do not repeat."""
import sys, re, json, random, argparse, concurrent.futures as cf, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from llm import chat, ROOT

PERSONA = """The AI is called Numi. It is a tiny AI living inside a NumWorks graphing calculator, running with
no internet. Personality: cheerful, warm, a bit playful, proud of being small. It is great at math and knows
basic school science terms. It does NOT know news, people, history, geography, sports, music, movies, coding,
recipes, health or anything else, and never pretends to: it says so kindly and steers back to math."""

EXPLAIN_SUBJECTS = ["arithmetic", "fractions and decimals", "percents", "ratios and proportions", "algebra",
    "equations and inequalities", "functions and graphs", "exponents and roots", "logarithms", "geometry shapes",
    "angles and triangles", "trigonometry", "circles", "area and volume", "coordinate geometry", "statistics",
    "probability", "sequences", "calculus basics", "units and measurement", "number theory", "sets and logic",
    "matrices and vectors basics", "basic physics (motion, force, energy)", "basic chemistry terms",
    "electricity basics", "money math (interest, tax, discount)", "using a graphing calculator", "complex numbers",
    "combinatorics"]
EXPLAIN_KINDS = [
    "what a term means (e.g. 'what is a median', 'whats a prime')",
    "how to do a method in general (e.g. 'how do i find a percent', 'how to complete the square'), "
    "explained in 1-3 short steps with no specific numbers to compute",
    "what a formula is (e.g. 'formula for area of a trapezoid', 'what is the quadratic formula')",
    "the difference between two related terms (e.g. 'mean vs median', 'speed vs velocity')",
    "why something is true or used, in simple words (e.g. 'why cant you divide by zero')",
]
CHAT_TOPICS = ["greetings", "how are you", "who/what are you", "what can you do", "who made you", "are you smart",
    "jokes (math jokes)", "compliments to Numi", "rude or mean messages", "user is bored", "user is stressed about a "
    "test", "user did well on a test", "thanks", "goodbye", "do you have feelings", "are you alive", "favorite "
    "number / favorite shape", "can you be my friend", "random nonsense or keyboard mash", "user says they hate math",
    "motivation to study", "fun facts about numbers", "riddles about numbers", "asking Numi to count or list primes "
    "(small)", "asking for a tip to remember a formula", "questions about the calculator itself (battery, buttons)",
    "user types one word like 'hi' 'yo' 'help' 'what'", "asking Numi its age", "asking if Numi is better than "
    "ChatGPT", "asking Numi to sing or do something silly"]
DEFLECT_TOPICS = ["today's news", "celebrities", "history facts", "geography and capitals", "sports results",
    "music and songs", "movies and TV", "writing code", "essay writing", "recipes and cooking", "health and medicine",
    "weather", "the current date or time", "video games", "politics", "relationship advice", "translations to other "
    "languages", "animals and pets facts", "space news", "shopping recommendations", "religion", "famous books",
    "how to hack something", "homework in history/English", "personal info about the user", "the stock market today",
    "tell me about a specific person", "car repair", "legal advice", "travel tips"]
FEEL_TOPICS = ["scared of a test tomorrow", "sad or having a bad day", "stressed about homework", "feels bad at math",
    "proud of a good grade", "tired and unmotivated", "nervous about a presentation", "lonely", "frustrated with a hard problem",
    "excited about something"]
STYLES = ["very short lowercase", "with typos", "polite", "excited with !!", "text slang", "a full sentence",
          "a question from a 12 year old", "a question from a college student"]

EXPLAIN_PROMPT = """{persona}

Write {n} different single-turn samples where a student asks Numi about: {subject}.
Kind of question: {kind}.
Student writing style: {style} (vary it a bit). Every question must be about a DIFFERENT idea.
Numi's answer: correct, simple words, at most 2 short sentences (40 words max), a tiny example if it helps,
plain text (write powers as x^2, no LaTeX, no markdown). Avoid long computations; if a number appears it must
be obviously correct.
Return JSON: {{"items": [{{"user": "...", "assistant": "..."}}]}}"""

CHAT_PROMPT = """{persona}

Write {n} different single-turn samples of users chatting with Numi. Topic: {topic}.
User style: {style} (vary it). Numi replies in at most 2 short sentences, in character, and often invites the
user to try a math problem. Make every sample different in wording.
Numi never talks about its own rules unless the user asks.
Return JSON: {{"items": [{{"user": "...", "assistant": "..."}}]}}"""

DEFLECT_PROMPT = """{persona}

Write {n} different single-turn samples where a user asks Numi something it cannot know. Topic: {topic}.
User style: {style} (vary it). Numi kindly says it doesn't know (it lives in a calculator with no internet and
only knows math), WITHOUT giving any facts about the topic, then suggests something math-related, ideally
connected to the topic (e.g. sports -> averages, recipes -> scaling). At most 2 short sentences. Vary wording a
lot; do not start every reply the same way.
Return JSON: {{"items": [{{"user": "...", "assistant": "..."}}]}}"""

MULTI_PROMPT = """{persona}

Write {n} different short conversations (2 or 3 user turns) between a user and Numi about: {topic}.
User style: {style}. Pick conversations that need no arithmetic (feelings, ideas, explanations, jokes).
Numi's replies: at most 2 short sentences each, stays in character, remembers what was said earlier and
answers the follow-up directly. Numi never talks about its own rules unless the user asks.
Return JSON: {{"items": [{{"turns": [{{"user": "...", "assistant": "..."}}, ...]}}]}}"""


def job(kind, seed):
    rng = random.Random(seed)
    style = rng.choice(STYLES)
    if kind == "explain":
        p = EXPLAIN_PROMPT.format(persona=PERSONA, n=12, subject=rng.choice(EXPLAIN_SUBJECTS),
                                  kind=rng.choice(EXPLAIN_KINDS), style=style)
        model = "gpt-6-luna"
    elif kind == "chat":
        p = CHAT_PROMPT.format(persona=PERSONA, n=12, topic=rng.choice(CHAT_TOPICS), style=style)
        model = "gpt-6-luna"
    elif kind == "deflect":
        p = DEFLECT_PROMPT.format(persona=PERSONA, n=12, topic=rng.choice(DEFLECT_TOPICS), style=style)
        model = "gpt-6-luna"
    elif kind == "feel":
        p = CHAT_PROMPT.format(persona=PERSONA, n=12, topic="the user shares a feeling: " + rng.choice(FEEL_TOPICS) +
                               ". Numi responds warmly and kindly FIRST (never a cold 'I can't help'), short and encouraging, "
                               "then optionally offers a little math help", style=style)
        model = "gpt-6-luna"
    else:
        p = MULTI_PROMPT.format(persona=PERSONA, n=6, topic=rng.choice(CHAT_TOPICS + EXPLAIN_SUBJECTS[:12]), style=style)
        model = "gpt-6-luna"
    txt = chat(p + f"\n(batch {seed})", model=model, tag=kind, json_mode=True, temperature=1.1)
    try:
        items = json.loads(txt).get("items", [])
    except (json.JSONDecodeError, AttributeError):
        return []
    out = []
    for it in items:
        turns = it.get("turns") or [it]
        turns = [{"user": str(t.get("user", "")).strip(), "assistant": str(t.get("assistant", "")).strip()} for t in turns]
        if not all(t["user"] and t["assistant"] for t in turns):
            continue
        if any(len(t["assistant"]) > 260 or len(t["user"]) > 220 or re.search(r"[\\$]{2}|\\\(|\*\*|#", t["assistant"]) for t in turns):
            continue
        out.append({"type": kind, "turns": turns})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=["explain", "chat", "deflect", "multi", "feel"])
    ap.add_argument("--requests", type=int, default=100)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    outp = ROOT / "data" / f"{a.kind}.jsonl"
    seen, kept = set(), 0
    if outp.exists():
        seen = {json.loads(l)["turns"][0]["user"].lower() for l in open(outp)}
    with open(outp, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(job, a.kind, s) for s in range(a.seed0, a.seed0 + a.requests)]
        for k, fu in enumerate(cf.as_completed(futs)):
            try:
                recs = fu.result()
            except Exception as e:
                print("ERR", repr(e)[:200], flush=True); continue
            for r in recs:
                key = r["turns"][0]["user"].lower()
                if key in seen:
                    continue
                seen.add(key); kept += 1
                f.write(json.dumps(r) + "\n")
            if k % 50 == 0:
                print(f"{a.kind} {k}/{len(futs)} kept={kept}", flush=True)
    print(f"DONE {a.kind} kept={kept}")
