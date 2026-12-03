"""Deterministic workloads, saved as JSONL so every run replays exactly the same prompts.

Each item: {"id", "class", "messages", "max_tokens", ["gold"], ["response_format"], ["meta"]}.

Token lengths are calibrated against the serving engine's own tokenizer through vLLM's
/tokenize endpoint (no transformers dependency); without a server a 4-chars-per-token estimate
is used and the item records which method produced its length.

  python -m common.workloads build w1-shared-system --out workloads/w1.jsonl --tokenize-url http://127.0.0.1:8000
"""

import argparse
import gzip
import json
import random
from pathlib import Path

import httpx

DATA = Path(__file__).resolve().parent.parent / "data"
SOURCES = {
    "gsm8k": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "humaneval": "https://github.com/openai/human-eval/raw/master/data/HumanEval.jsonl.gz",
    "dolly": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
}
WORDS = ("system policy request customer order account billing refund shipping warranty identity verify record "
         "case agent outcome document section clause data privacy security review approve deny escalate region "
         "service level response time priority ticket product version release support contract renewal invoice "
         "payment method address delivery return damaged replacement credit balance limit report audit log").split()


# ---------- I/O ----------

def load_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(items: list[dict], path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def dataset(name: str) -> list[dict]:
    """Downloads once into data/ (gitignored)."""
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        raw = httpx.get(SOURCES[name], follow_redirects=True, timeout=120).raise_for_status().content
        if SOURCES[name].endswith(".gz"):
            raw = gzip.decompress(raw)
        path.write_bytes(raw)
    return load_jsonl(path)


# ---------- token counting ----------

class TokenCounter:
    def __init__(self, url: str | None = None, model: str | None = None):
        self.url, self.model = (url.rstrip("/") if url else None), model
        self.method = "vllm_tokenize" if url else "chars_div_4"

    def count(self, text: str) -> int:
        if not self.url:
            return max(1, len(text) // 4)
        body = {"prompt": text, "add_special_tokens": False}
        if self.model:
            body["model"] = self.model
        r = httpx.post(f"{self.url}/tokenize", json=body, timeout=60).raise_for_status().json()
        return r["count"]


def text_of_tokens(counter: TokenCounter, n: int, rng: random.Random) -> str:
    """Pseudo-English text of exactly n tokens (by the counter), via binary search on word count."""
    words = [rng.choice(WORDS) for _ in range(n * 2 + 16)]
    lo, hi = 1, len(words)
    while lo < hi:  # smallest word count with >= n tokens
        mid = (lo + hi) // 2
        if counter.count(" ".join(words[:mid])) >= n:
            hi = mid
        else:
            lo = mid + 1
    text = " ".join(words[:lo])
    while counter.count(text) > n and " " in text:  # trim any overshoot
        text = text.rsplit(" ", 1)[0]
    for _ in range(64):  # word granularity can leave it short: pad with " a" (one token in BPE vocabularies)
        if counter.count(text) >= n:
            break
        text += " a"
    return text


def _doc(rng: random.Random, counter: TokenCounter, n: int, title: str) -> str:
    return f"{title}\n" + text_of_tokens(counter, n, rng)


# ---------- builders ----------

def synthetic(counter, input_tokens: int, count: int, max_tokens: int = 256, seed: int = 0) -> list[dict]:
    """Exact-length prompts for the 01 sweeps (unique, so prefix caching cannot help)."""
    rng = random.Random(seed * 100003 + input_tokens)
    return [{"id": f"in{input_tokens}-{i}", "class": f"in{input_tokens}", "max_tokens": max_tokens,
             "messages": [{"role": "user", "content": f"[{i}] " + text_of_tokens(counter, input_tokens, rng)}],
             "meta": {"length_method": counter.method}} for i in range(count)]


QUESTIONS = ["What is the refund window?", "Who approves exceptions?", "How is identity verified?",
             "What must the agent record?", "When is a case escalated?", "Summarise the shipping rules.",
             "What happens to damaged items?", "How are invoices corrected?", "List the privacy duties.",
             "What is the response time target?", "Can a gift card be refunded?", "Who owns the audit log?"]


def shared_system(counter, prefix_tokens=2000, n=96, max_tokens=64, seed=1) -> list[dict]:
    """W1: one long system prompt shared by every request + a unique question."""
    system = _doc(random.Random(seed), counter, prefix_tokens, "SUPPORT POLICY")
    return [{"id": f"w1-{i}", "class": "w1-shared-system", "max_tokens": max_tokens,
             "messages": [{"role": "system", "content": system},
                          {"role": "user", "content": f"Q{i}: {QUESTIONS[i % len(QUESTIONS)]}"}]} for i in range(n)]


def unique_prefix(counter, prefix_tokens=2000, n=96, max_tokens=64, seed=2) -> list[dict]:
    """W4 (control): same shape as W1 but every system prompt differs, so nothing can be reused."""
    return [{"id": f"w4-{i}", "class": "w4-unique-prefix", "max_tokens": max_tokens,
             "messages": [{"role": "system", "content": _doc(random.Random(seed * 1000 + i), counter,
                                                             prefix_tokens, f"POLICY {i}")},
                          {"role": "user", "content": f"Q{i}: {QUESTIONS[i % len(QUESTIONS)]}"}]} for i in range(n)]


def multiturn(counter, conversations=20, turns=8, turn_tokens=150, max_tokens=64, seed=3) -> list[dict]:
    """W2: conversations whose history grows each turn; items interleave conversations turn by turn.
    Assistant turns are fixed text so the history (and therefore the prefix) is deterministic."""
    rng = random.Random(seed)
    convs = [[{"role": "system", "content": "You are a concise assistant."}] for _ in range(conversations)]
    items = []
    for t in range(turns):
        for c, hist in enumerate(convs):
            hist.append({"role": "user", "content": text_of_tokens(counter, turn_tokens, rng)})
            items.append({"id": f"w2-c{c}-t{t}", "class": f"w2-turn{t}", "max_tokens": max_tokens,
                          "messages": [dict(m) for m in hist], "meta": {"turn": t, "conversation": c}})
            hist.append({"role": "assistant", "content": f"Noted point {t} for conversation {c}."})
    return items


def rag(counter, doc_sets=8, doc_tokens=4000, questions=25, max_tokens=64, seed=4, cls="w3-rag") -> list[dict]:
    """W3 (and W6 with many sets): document sets queried repeatedly in random order."""
    rng = random.Random(seed)
    docs = [_doc(random.Random(seed * 1000 + d), counter, doc_tokens, f"DOCUMENT SET {d}") for d in range(doc_sets)]
    pairs = [(d, q) for d in range(doc_sets) for q in range(questions)]
    rng.shuffle(pairs)
    return [{"id": f"{cls}-d{d}-q{q}", "class": cls, "max_tokens": max_tokens, "meta": {"doc_set": d},
             "messages": [{"role": "system", "content": "Answer only from the documents.\n\n" + docs[d]},
                          {"role": "user", "content": QUESTIONS[q % len(QUESTIONS)] + f" (q{q})"}]}
            for d, q in pairs]


def shared_fraction(counter, total_tokens=4000, fractions=(0, .25, .5, .75, .95), per=32, max_tokens=64, seed=5):
    """W5: prompts of fixed length where a given fraction is a shared leading prefix."""
    items = []
    for f in fractions:
        shared_n = int(total_tokens * f)
        shared = text_of_tokens(counter, shared_n, random.Random(seed)) if shared_n else ""
        for i in range(per):
            tail = text_of_tokens(counter, total_tokens - shared_n, random.Random(seed * 7919 + i * 31 + int(f * 100)))
            items.append({"id": f"w5-{int(f*100)}-{i}", "class": f"w5-share{int(f*100)}", "max_tokens": max_tokens,
                          "messages": [{"role": "user", "content": (shared + " " if shared else "") + f"[{i}] " + tail}],
                          "meta": {"shared_fraction": f}})
    return items


# ---------- realistic mix (04, 05, 08, 09) ----------

def _gsm8k_gold(answer: str) -> str:
    return answer.split("####")[-1].strip().replace(",", "")


def mix(counter, n=600, seed=9, shares=None) -> list[dict]:
    """Realistic mix: chat (Dolly), RAG (shared docs), agent system prompts, math (GSM8K),
    code (HumanEval), long summarisation. Math/code items carry gold answers for grading."""
    shares = shares or {"chat": .35, "rag": .20, "agent": .15, "math": .15, "code": .10, "long": .05}
    rng = random.Random(seed)
    dolly = [d for d in dataset("dolly") if not d.get("context")]
    gsm = dataset("gsm8k")
    he = dataset("humaneval")
    rag_docs = [_doc(random.Random(seed * 10 + d), counter, rng.choice([2000, 3000, 4000]), f"KNOWLEDGE BASE {d}")
                for d in range(6)]
    agent_sys = [_doc(random.Random(seed * 20 + a), counter, 1500, f"AGENT INSTRUCTIONS {a}") for a in range(3)]
    long_docs = [_doc(random.Random(seed * 30 + k), counter, rng.choice([6000, 8000, 10000]), f"REPORT {k}")
                 for k in range(4)]
    items = []
    for i in range(n):
        cls = rng.choices(list(shares), weights=list(shares.values()))[0]
        if cls == "chat":
            d = rng.choice(dolly)
            it = {"messages": [{"role": "user", "content": d["instruction"]}], "max_tokens": 256}
        elif cls == "rag":
            it = {"messages": [{"role": "system", "content": "Answer from the knowledge base.\n\n" + rng.choice(rag_docs)},
                               {"role": "user", "content": rng.choice(QUESTIONS)}], "max_tokens": 192}
        elif cls == "agent":
            it = {"messages": [{"role": "system", "content": rng.choice(agent_sys)},
                               {"role": "user", "content": f"Task {i}: {rng.choice(QUESTIONS)} Reply in JSON."}],
                  "max_tokens": 192}
        elif cls == "math":
            g = rng.choice(gsm)
            it = {"messages": [{"role": "user", "content": g["question"] +
                                "\nSolve step by step and finish with 'Answer: <number>'."}],
                  "max_tokens": 512, "gold": {"type": "gsm8k", "answer": _gsm8k_gold(g["answer"])}}
        elif cls == "code":
            h = rng.choice(he)
            it = {"messages": [{"role": "user", "content": "Complete this Python function. Return only the full "
                                "function in a ```python block.\n\n" + h["prompt"]}],
                  "max_tokens": 512, "gold": {"type": "humaneval", "task_id": h["task_id"], "prompt": h["prompt"],
                                               "test": h["test"], "entry_point": h["entry_point"]}}
        else:
            it = {"messages": [{"role": "user", "content": "Summarise the key points of this report in 5 bullets.\n\n"
                                + rng.choice(long_docs)}], "max_tokens": 256}
        items.append({"id": f"mix-{i}", "class": cls, **it})
    return items


BUILDERS = {
    "w1-shared-system": shared_system, "w2-multiturn": multiturn, "w3-rag": rag,
    "w4-unique-prefix": unique_prefix, "w5-shared-fraction": shared_fraction,
    "w6-eviction": lambda c, **k: rag(c, doc_sets=40, questions=6, cls="w6-eviction", **k),
    "mix": mix,
}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("name", choices=sorted(BUILDERS) + ["synthetic"])
    b.add_argument("--out", required=True)
    b.add_argument("--tokenize-url", help="vLLM server root (not /v1) for exact token lengths")
    b.add_argument("--model")
    b.add_argument("--input-tokens", type=int, default=512)
    b.add_argument("--count", type=int, default=64)
    b.add_argument("--n", type=int)
    a = ap.parse_args()
    counter = TokenCounter(a.tokenize_url, a.model)
    if a.name == "synthetic":
        items = synthetic(counter, a.input_tokens, a.count)
    else:
        kwargs = {"n": a.n} if a.n and a.name in ("mix", "w1-shared-system", "w4-unique-prefix") else {}
        items = BUILDERS[a.name](counter, **kwargs)
    write_jsonl(items, a.out)
    classes = {}
    for it in items:
        classes[it["class"]] = classes.get(it["class"], 0) + 1
    print(f"{len(items)} items -> {a.out} ({counter.method}); classes: {classes}")


if __name__ == "__main__":
    main()

