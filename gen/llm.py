"""Shared teacher-model client with a spend ledger and a hard budget cap."""
import os, json, time, threading, pathlib
from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_env():
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_env()
CLIENT = OpenAI(base_url=os.environ["AZURE_BASE"], api_key=os.environ["AZURE_API_KEY"], max_retries=6, timeout=180)
PRICES = {"gpt-6-luna": (0.10, 0.50), "DeepSeek-V4.1-Flash": (0.30, 1.20)}  # USD per 1M tokens in/out
LEDGER = ROOT / "data" / "spend.jsonl"
CAP_USD = float(os.environ.get("MAX_USD", "300"))  # whole-project cap, well under the $1000 budget
_lock = threading.Lock()


def spent():
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(l)["usd"] for l in LEDGER.read_text().splitlines() if l.strip())


_spent = [spent()]


def chat(prompt, model="gpt-6-luna", tag="", system=None, temperature=1.0, max_tokens=8000, json_mode=False):
    if _spent[0] >= CAP_USD:
        raise RuntimeError(f"budget cap ${CAP_USD} reached (spent ${_spent[0]:.2f})")
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    kw = dict(model=model, messages=msgs, max_completion_tokens=max_tokens)
    if model.startswith("DeepSeek"):
        kw["temperature"] = temperature
    if json_mode:
        kw["response_format"] = {"type": "json_object"}
    r = CLIENT.chat.completions.create(**kw)
    pin, pout = PRICES[model]
    usd = r.usage.prompt_tokens / 1e6 * pin + r.usage.completion_tokens / 1e6 * pout
    with _lock:
        _spent[0] += usd
        LEDGER.parent.mkdir(exist_ok=True)
        with open(LEDGER, "a") as f:
            f.write(json.dumps(dict(t=time.time(), model=model, tag=tag, tin=r.usage.prompt_tokens,
                                    tout=r.usage.completion_tokens, usd=usd)) + "\n")
    return r.choices[0].message.content or ""
