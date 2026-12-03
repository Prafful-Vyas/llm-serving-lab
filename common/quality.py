"""Quality checks with automatic grading (projects 02, 04, 08, 09).

GSM8K exact match, HumanEval pass@1 (model code runs in a separate process with a timeout; run
it on the disposable GPU box or in a container, never on a machine with secrets), JSON-schema
adherence, needle-in-a-haystack retrieval, and greedy-output agreement with a reference run.
"""

import json
import os
import random
import re
import subprocess
import sys
import tempfile

from common.workloads import TokenCounter, text_of_tokens


def extract_number(text: str) -> str | None:
    """Final numeric answer: prefers 'Answer: N', else the last number in the text."""
    m = re.search(r"Answer:\s*\$?\s*(-?[\d,]*\.?\d+)", text or "")
    nums = [m.group(1)] if m else re.findall(r"-?\d[\d,]*\.?\d*", text or "")
    if not nums:
        return None
    n = nums[-1].replace(",", "").rstrip(".")
    try:
        f = float(n)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def gsm8k_correct(text: str, gold: str) -> bool:
    got = extract_number(text)
    return got is not None and float(got) == float(gold)


def _code_block(text: str) -> str:
    m = re.findall(r"```(?:python)?\n(.*?)```", text or "", re.S)
    return m[0] if m else (text or "")


def humaneval_pass(text: str, gold: dict, timeout_s: float = 10) -> bool:
    """Runs the model's completion against the task's tests in a subprocess."""
    code = _code_block(text)
    if f"def {gold['entry_point']}" not in code:
        code = gold["prompt"] + code  # model returned only the body
    program = f"{code}\n\n{gold['test']}\n\ncheck({gold['entry_point']})\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, "-I", path], cwd=d, capture_output=True, timeout=timeout_s,
                               env={"PATH": os.environ.get("PATH", "")})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def grade(item: dict, text: str) -> bool | None:
    """None when the item has no automatic grader (chat, RAG, summaries)."""
    g = item.get("gold")
    if not g:
        return None
    if g["type"] == "gsm8k":
        return gsm8k_correct(text, g["answer"])
    if g["type"] == "humaneval":
        return humaneval_pass(text, g)
    if g["type"] == "json":
        return json_valid(text, g["keys"])
    if g["type"] == "needle":
        return g["code"] in (text or "")
    return None


# ---------- extra sets for project 02 ----------

JSON_TASKS = [("person", {"name": str, "age": int, "city": str}), ("order", {"id": str, "items": list, "total": float}),
              ("event", {"title": str, "date": str, "attendees": int}), ("book", {"title": str, "author": str, "year": int}),
              ("ticket", {"id": str, "priority": str, "open": bool})]


def json_valid(text: str, keys: dict) -> bool:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return False
    types = {"str": str, "int": int, "float": (int, float), "list": list, "bool": bool}
    return all(k in obj and isinstance(obj[k], types[t]) and not (t == "int" and isinstance(obj[k], bool))
               for k, t in keys.items())


def json_items(n=50, seed=11) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for i in range(n):
        name, schema = JSON_TASKS[i % len(JSON_TASKS)]
        keys = {k: t.__name__ for k, t in schema.items()}
        out.append({"id": f"json-{i}", "class": "json", "max_tokens": 200,
                    "messages": [{"role": "user", "content":
                                  f"Invent a realistic {name} #{rng.randint(1, 999)}. Reply with only a JSON object "
                                  f"with exactly these keys and types: {json.dumps(keys)}."}],
                    "gold": {"type": "json", "keys": keys}})
    return out


def needle_items(counter: TokenCounter, lengths=(4000, 8000), per=10, seed=12) -> list[dict]:
    rng = random.Random(seed)
    out = []
    for L in lengths:
        for i in range(per):
            code = f"{rng.choice('ABCDEFGH')}{rng.randint(1000, 9999)}-{rng.choice('XYZ')}"
            hay = text_of_tokens(counter, L, random.Random(seed * 100 + L + i)).split(" ")
            pos = int(len(hay) * (i + 0.5) / per)  # needle depth varies 5%..95%
            hay.insert(pos, f"The vault access code is {code}.")
            out.append({"id": f"needle-{L}-{i}", "class": f"needle{L}", "max_tokens": 32,
                        "messages": [{"role": "user", "content": " ".join(hay) + "\n\nWhat is the vault access code? "
                                      "Reply with the code only."}],
                        "gold": {"type": "needle", "code": code}, "meta": {"depth": (i + 0.5) / per}})
    return out


def agreement(ref: dict[str, str], other: dict[str, str]) -> dict:
    """Share of identical greedy outputs and mean first-divergence position (characters)."""
    common = [k for k in ref if k in other]
    same = sum(ref[k] == other[k] for k in common)
    div = []
    for k in common:
        a, b = ref[k] or "", other[k] or ""
        if a != b:
            div.append(next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))))
    return {"items": len(common), "identical_share": round(same / len(common), 3) if common else None,
            "mean_first_divergence_chars": round(sum(div) / len(div), 1) if div else None}


# ---------- fixed graded sets ----------

def gsm8k_items(n=200, seed=13) -> list[dict]:
    from common.workloads import _gsm8k_gold, dataset
    rows = dataset("gsm8k")
    pick = random.Random(seed).sample(range(len(rows)), n)
    return [{"id": f"gsm8k-{i}", "class": "gsm8k", "max_tokens": 512,
             "messages": [{"role": "user", "content": rows[i]["question"] +
                           "\nSolve step by step and finish with 'Answer: <number>'."}],
             "gold": {"type": "gsm8k", "answer": _gsm8k_gold(rows[i]["answer"])}} for i in pick]


def humaneval_items(n=164) -> list[dict]:
    from common.workloads import dataset
    return [{"id": h["task_id"], "class": "humaneval", "max_tokens": 512,
             "messages": [{"role": "user", "content": "Complete this Python function. Return only the full function "
                           "in a ```python block.\n\n" + h["prompt"]}],
             "gold": {"type": "humaneval", "task_id": h["task_id"], "prompt": h["prompt"], "test": h["test"],
                      "entry_point": h["entry_point"]}} for h in dataset("humaneval")[:n]]


def run_graded(url_v1: str, model: str, items: list[dict], concurrency: int = 8, headers=None) -> list[dict]:
    """Generates greedily for every item once and grades it. Returns per-item rows."""
    import asyncio
    from common.loadgen import LoadSpec, run
    spec = LoadSpec(url=url_v1, model=model, items=items, concurrency=concurrency, requests=len(items),
                    warmup=0, headers=headers or {})
    records, _ = asyncio.run(run(spec))
    by_id = {it["id"]: it for it in items}
    rows = []
    for r in records:
        it = by_id[r["id"]]
        rows.append({"id": r["id"], "class": it["class"], "ok": r["ok"], "text": r.get("text"),
                     "correct": grade(it, r.get("text") or "") if r["ok"] else False,
                     "backend": r.get("backend"), "route_reason": r.get("route_reason"),
                     "escalated": r.get("escalated"), "ttft": r.get("ttft"), "e2e": r.get("e2e"),
                     "prompt_tokens": r.get("prompt_tokens"), "completion_tokens": r.get("completion_tokens")})
    return rows
