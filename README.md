# Numi

A tiny language model that runs entirely on a NumWorks calculator (tested on the N0120). No internet, no phone, no computer: the whole model is about 2 MB and runs inside a normal external app (`.nwa`).

Numi answers math questions in plain English. It never does arithmetic in its head: it writes a calculator expression, the app computes it, and Numi explains the result. It also chats a little and says so when a question isn't about math.

![Numi running in the NumWorks simulator](app/screenshots/demo.png)

## Install

1. Download `numi.nwa` from the [latest release](../../releases/latest).
2. Plug in your calculator and install it at [my.numworks.com](https://my.numworks.com/apps) (or `cd app && make install`).
3. Open Numi from the home screen.

Typing: press **alpha** for letters (twice to lock), **shift + ÷** for `%`, **EXE** to send, **Var** for a new chat. External apps are disabled in exam mode.

## Try asking

`tip 18% on 54.20` · `solve 4x+19=8x-21` · `x^2-5x+6=0` · `walking 5 km/h for 90 minutes how far` · `seconds in a day` · `log 1000` · `what is slope` · `who are you`

## How good is it

Scored with the exact 4-bit C engine that runs on the calculator, on questions it never trained on:

| Test | Score |
|---|---|
| Standard math problems (percents, equations, geometry, conversions…) | 92% |
| Varied everyday and school questions | 67% |
| 30 everyday questions in unseen wording | 63% |

It is small (about 3.6M parameters), so it only knows math and basic school terms, gets confused by long or unusual questions, and remembers about 128 tokens of conversation.

## How it works

- **Model:** a small Llama-style transformer (6 layers, width 224, one shared key/value head, 3,072-token vocabulary), trained with 4-bit-aware training and stored as 4-bit weights read straight from flash. About 60 KB of RAM.
- **Calculator tool:** the model writes `<calc>expression<res>`, the app evaluates it (same parser in Python and C) and inserts the result. Results are excluded from the training loss, so the model learns to use them, never to invent them.
- **Data:** math problems written by an LLM and kept only if their calculator steps reproduce the correct answer; varied questions invented by an LLM and kept only if a second, independent solve agrees; template drills; short chat; and simple English text (TinyStories, Simple English Wikipedia).

## Repo layout

| Folder | What |
|---|---|
| `gen/` | Data generators and the calculator tool (`calc.py`) |
| `train/` | Model, corpus builder, training, Python chat/eval |
| `engine/` | C inference engine (`numi.c`), 4-bit exporter, benchmarks |
| `app/` | NumWorks app (UI, keypad input, Makefile) |

## Build it yourself

```sh
# 1. data (needs an OpenAI-compatible endpoint in .env, see .env.example)
python gen/gen_math.py --n 10000
python gen/gen_open.py --requests 1000
python gen/gen_text.py --kind chat --requests 200
python gen/gen_templates.py --n 250000

# 2. train
python train/build_corpus.py --data data --raw raw --out corpus --vocab 3072
python train/train.py --corpus corpus --out ckpt/numi.pt --ffn 544 --tokens 1.5e9 --qat_frac 0.3 --compile

# 3. export + test on your computer
python engine/export.py --ckpt ckpt/numi.pt --tok corpus/tok.model --out numi.bin --carray numi_model.c
cc -O2 -o host_test engine/host_test.c engine/numi.c -lm && ./host_test numi.bin "tip 15% on 42"

# 4. build the calculator app (needs arm-none-eabi-gcc and Node)
cd app && make ENGINE=real MODEL_C=../numi_model.c
```

Pretrained weights: [huggingface.co/dennny123/numi](https://huggingface.co/dennny123/numi).

## License

Code: MIT. Not affiliated with NumWorks.
