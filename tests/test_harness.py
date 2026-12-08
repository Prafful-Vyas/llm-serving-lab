import asyncio

import pytest

from common import metrics_scrape, quality, stats, workloads
from common.loadgen import LoadSpec, Slo, parse_schedule, run, summarize
from common.server import parse_startup_log

COUNTER = workloads.TokenCounter()  # chars/4, no server


def test_text_of_tokens_hits_exact_length_with_server_tokenizer(mock_engine):
    root, _ = mock_engine()
    counter = workloads.TokenCounter(root, "mock-model")
    import random
    for n in (16, 300, 2000):
        assert counter.count(workloads.text_of_tokens(counter, n, random.Random(n))) == n


def test_workloads_are_deterministic_and_shaped_as_designed():
    a, b = workloads.shared_system(COUNTER, n=8), workloads.shared_system(COUNTER, n=8)
    assert a == b
    assert len({it["messages"][0]["content"] for it in a}) == 1  # W1: one shared system prompt
    w4 = workloads.unique_prefix(COUNTER, n=8)
    assert len({it["messages"][0]["content"] for it in w4}) == 8  # W4: all different
    w2 = workloads.multiturn(COUNTER, conversations=2, turns=3)
    assert [len(it["messages"]) for it in w2 if it["meta"]["conversation"] == 0] == [2, 4, 6]
    w5 = workloads.shared_fraction(COUNTER, total_tokens=400, fractions=(0, .5), per=2)
    assert {it["class"] for it in w5} == {"w5-share0", "w5-share50"}


def test_closed_and_open_loop_against_mock(mock_engine):
    root, engine = mock_engine(tpot_ms=20)
    items = workloads.synthetic(COUNTER, 64, 8, max_tokens=8)
    recs, wall = asyncio.run(run(LoadSpec(url=root + "/v1", model="mock-model", items=items, concurrency=4,
                                          requests=16, warmup=1)))
    s = summarize(recs, wall)
    assert s["ok"] == 16 and s["completion_tokens"] == 16 * 8 and s["ttft_p50_ms"] > 0 and s["tpot_p50_ms"] > 0
    recs, wall = asyncio.run(run(LoadSpec(url=root + "/v1", model="mock-model", items=items,
                                          schedule=[(2.0, 5.0)], warmup=0, seed=1)))
    assert 3 <= len(recs) <= 25 and all(r["ok"] for r in recs)  # ~10 Poisson arrivals in 2 s
    assert max(r["t_send"] for r in recs) < 2.2


def test_open_loop_exposes_queueing_that_closed_loop_hides(mock_engine):
    root, _ = mock_engine(max_num_seqs=2, tpot_ms=20)
    items = workloads.synthetic(COUNTER, 64, 4, max_tokens=10)
    recs, wall = asyncio.run(run(LoadSpec(url=root + "/v1", model="mock-model", items=items,
                                          schedule=[(2.0, 30.0)], warmup=0)))
    s = summarize(recs, wall, Slo(ttft_s=0.1))
    assert s["ttft_p95_ms"] > 500  # arrivals far above 2-slot capacity queue up
    assert s["goodput_req_per_s"] < s["req_per_s"]


def test_prefix_cache_hit_rate_from_metrics_shared_vs_unique(mock_engine):
    root, _ = mock_engine(kv_tokens=200000)
    shared = workloads.shared_system(COUNTER, prefix_tokens=1000, n=10, max_tokens=4)
    unique = workloads.unique_prefix(COUNTER, prefix_tokens=1000, n=10, max_tokens=4)
    rates = {}
    for name, items in (("shared", shared), ("unique", unique)):
        before = metrics_scrape.snapshot(root)
        recs, _ = asyncio.run(run(LoadSpec(url=root + "/v1", model="mock-model", items=items, concurrency=1,
                                           requests=10, warmup=0)))
        rates[name] = metrics_scrape.delta(before, metrics_scrape.snapshot(root))
        rates[name + "_cached"] = sum(r["cached_tokens"] for r in recs)
    assert rates["shared"]["prefix_cache_hit_rate"] > 0.8
    assert rates["unique"]["prefix_cache_hit_rate"] < 0.05
    assert rates["shared"]["metric_names"]["prefix_cache_hits"] == "vllm:prefix_cache_hits_total"
    assert rates["shared_cached"] > 0 and rates["unique_cached"] == 0


def test_metric_name_fallback_for_older_vllm():
    old = metrics_scrape.parse("vllm:gpu_prefix_cache_queries_total 100\nvllm:gpu_prefix_cache_hits_total 40\n"
                               "vllm:gpu_cache_usage_perc 0.5\n")
    new = metrics_scrape.parse("vllm:gpu_prefix_cache_queries_total 200\nvllm:gpu_prefix_cache_hits_total 140\n"
                               "vllm:gpu_cache_usage_perc 0.6\n")
    d = metrics_scrape.delta(old, new)
    assert d["prefix_cache_hit_rate"] == 1.0 and d["kv_cache_usage_end"] == 0.6
    assert d["metric_names"]["kv_cache_usage"] == "vllm:gpu_cache_usage_perc"


def test_startup_log_parsing():
    log = ("INFO Model loading took 28.93 GiB memory and 12.1 seconds\n"
           "INFO GPU KV cache size: 123,456 tokens\n"
           "INFO Maximum concurrency for 8,192 tokens per request: 15.07x\n"
           "INFO Using MarlinLinearKernel for GPTQMarlinLinearMethod\n")
    f = parse_startup_log(log)
    assert f["weights_gib"] == 28.93 and f["kv_cache_tokens"] == 123456
    assert f["max_concurrency_at_len"] == {"tokens": 8192, "x": 15.07}


@pytest.mark.parametrize("text,gold,ok", [("so 18 eggs. Answer: 18", "18", True), ("Answer: $1,250", "1250", True),
                                          ("it is 17", "18", False), ("Answer: 3.0", "3", True)])
def test_gsm8k_scoring(text, gold, ok):
    assert quality.gsm8k_correct(text, gold) is ok


def test_humaneval_execution_pass_and_fail():
    gold = {"prompt": "def add(a, b):\n", "entry_point": "add",
            "test": "def check(f):\n    assert f(2, 3) == 5\n"}
    assert quality.humaneval_pass("```python\ndef add(a, b):\n    return a + b\n```", gold)
    assert not quality.humaneval_pass("```python\ndef add(a, b):\n    return a - b\n```", gold)
    assert not quality.humaneval_pass("```python\ndef add(a, b):\n    while True: pass\n```", gold, timeout_s=2)


def test_json_and_needle_graders():
    assert quality.json_valid('Sure: {"name": "A", "age": 3, "city": "X"}', {"name": "str", "age": "int", "city": "str"})
    assert not quality.json_valid('{"name": "A", "age": "3"}', {"name": "str", "age": "int"})
    items = quality.needle_items(COUNTER, lengths=(400,), per=3)
    assert all(it["gold"]["code"] in it["messages"][0]["content"] for it in items)


def test_stats():
    assert stats.pct([1, 2, 3, 4], 0.5) == 2.5
    acc, lo, hi = stats.bootstrap_ci([True] * 80 + [False] * 20)
    assert acc == 0.8 and lo < 0.8 < hi
    d, lo, hi = stats.paired_bootstrap_diff([True] * 50, [True] * 40 + [False] * 10)
    assert d == 0.2 and lo > 0
    assert parse_schedule("60:1,30:4") == [(60.0, 1.0), (30.0, 4.0)]


def test_salted_passes_do_not_inherit_a_previous_pass_cache(mock_engine):
    """Regression (found on real vLLM in CI): re-sending the same 'unique' prompts at a second concurrency
    level hit the cache filled by the first pass. Each pass must start cold."""
    import importlib.util
    from pathlib import Path
    from common.experiment import run_point
    spec = importlib.util.spec_from_file_location("pc_run", Path(__file__).parent.parent / "03-prefix-caching" / "run.py")
    pc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pc)
    root, _ = mock_engine(kv_tokens=500_000)  # big enough that nothing is evicted
    items = workloads.unique_prefix(COUNTER, prefix_tokens=400, n=6, max_tokens=2)
    hits = [run_point(root, "mock-model", items, concurrency=c, requests=len(items), repeats=2, warmup=0,
                      item_transform=pc.salted(f"w4-c{c}"))["aggregate"]["prefix_cache_hit_rate"]["max"] for c in (1, 4)]
    assert all(h < 0.05 for h in hits), hits
    unsalted = run_point(root, "mock-model", items, concurrency=1, requests=len(items), repeats=2, warmup=0)
    assert unsalted["aggregate"]["prefix_cache_hit_rate"]["max"] > 0.5  # what the bug looked like
