# LLM Serving Lab

Nine hands-on projects in self-hosted LLM inference. They go from a single vLLM deployment to a small control plane with routing, prefix caching, metering, fallback and a capped escalation path to a commercial API. Each folder holds:

- a `DESIGN.md`: goal, experiment matrix, metrics, acceptance criteria;
- a `run.py` that executes the experiment and writes `results/*.json`;
- a `report.py` that builds `REPORT.md` and charts **only** from those result files.

## Status

| | |
|---|---|
| Built | All nine runners and reports; the shared harness (`common/`); dashboards and alerts as code (07). In `llm-inference-gateway`: tokenizer-based routing, regex and length rules, a per-request decision log, a capped and switchable Claude escalation path (E1–E3). |
| Verified | **Unit tests** for the harness (load generator, workloads, metric parsing, graders, statistics) and for the observability config (every metric in a panel or alert is documented; the dashboard JSON matches its generator). **`scripts/smoke_mock.py`** runs every project in `--quick` mode against a vLLM-like mock engine and a mock Anthropic API, through the real gateway, and asserts each design's invariants (see below). |
| Not yet run | The real measurements on a 7B–14B model, which need a rented GPU: see [GPU_SESSION.md](GPU_SESSION.md). No GPU result exists yet, and no number from a mock run may appear in a report or on a resume. |

Invariants the smoke suite asserts:

- **03:** the unique-prefix control gets no prefix-cache hits; the shared prompt gets over 50%.
- **04:** routing splits traffic as configured, and the fallback fires under overload.
- **06:** overload shows up in TTFT.
- **08:** no cap overshoot across 50 concurrent escalations, and zero escalations after the kill switch.
- **09:** the load generator's records and the gateway decision log agree request for request, and the chaos kill/restart completes.

```bash
pip install -r requirements.txt -r ../llm-inference-gateway/requirements.txt
pytest                         # harness + observability config
python scripts/smoke_mock.py   # every project end to end on mocks (~15 min)
```

| # | Project | Level | Depends on | GPU hours (est.) |
|---|---|---|---|---|
| 01 | [Single-model serving baseline](01-serving-baseline/DESIGN.md) | Foundational | – | 3–4 |
| 02 | [Quantization comparison](02-quantization-comparison/DESIGN.md) | Foundational | 01 | 4–5 |
| 03 | [Prefix caching experiment](03-prefix-caching/DESIGN.md) | Foundational | 01 | 2–3 |
| 04 | [Two-model routing prototype](04-two-model-routing/DESIGN.md) | Intermediate | 01 | 3–4 |
| 05 | [Cost-per-token measurement](05-cost-per-token/DESIGN.md) | Intermediate | 03, 04 | 2–3 |
| 06 | [Load and latency stress test](06-load-stress-test/DESIGN.md) | Intermediate | 01 | 4–5 |
| 07 | [Observability dashboard](07-observability-dashboard/DESIGN.md) | Target work | 01 (runs alongside all) | 1–2 |
| 08 | [Hybrid escalation path](08-hybrid-escalation/DESIGN.md) | Target work | 04 | 1–2 (+ API spend ≤ $5) |
| 09 | [End-to-end mini control plane](09-mini-control-plane/DESIGN.md) | Target work | 03–08 | 5–6 |

**Suggested order:** 01 → 07 (set up dashboards early so every later run is observed) → 03 → 02 → 06 → 04 → 05 → 08 → 09. Total: about 25–35 GPU hours.

## Hardware plan

This laptop (GTX 1650, 4 GB, Windows, no Docker or WSL) cannot run 7B–14B models in vLLM. All GPU work runs on a **rented Linux GPU box**. CPU-only pieces (router logic, metering, dashboards against recorded data) can be built locally first.

| Option | VRAM | FP8 | Fits | Use for |
|---|---|---|---|---|
| **NVIDIA L40S (recommended)** | 48 GB | Yes (Ada) | 14B BF16 (~29 GB weights) plus KV cache; 3B + 14B side by side | Every project |
| NVIDIA L4 | 24 GB | Yes (Ada) | 7B BF16 (~15 GB), 14B only as AWQ/GPTQ 4-bit | Cheap runs of 01–03 on 7B |
| A100 80 GB / H100 80 GB | 80 GB | H100 only | Everything, with headroom | When an L40S is unavailable; H100 needed for FP8 if L40S is not |

- **Rent by the hour** (RunPod, Lambda, Vast.ai or a cloud spot instance). Check current prices on the day; community-cloud L40S rates have typically been around $1/hour, but this is an estimate to verify.
- **Write every GPU price into the run metadata**, because project 05's cost numbers depend on it.
- **Batch the GPU work into a few sessions.** Prepare scripts, workloads and dashboards locally, then rent, run and tear down. Copy the model weights to a persistent volume so they aren't downloaded on every session.

## Models

Keep one model family across all projects so results stay comparable:

| Role | Model | Why |
|---|---|---|
| Main ("large") | `Qwen/Qwen2.5-14B-Instruct` | 14B, Apache-2.0, official AWQ/GPTQ variants |
| Mid / baseline | `Qwen/Qwen2.5-7B-Instruct` | 7B point for the size sweep in 01 |
| Small (router target) | `Qwen/Qwen2.5-3B-Instruct` | Small enough to co-host with 14B on one L40S |
| Quantized variants | `Qwen/Qwen2.5-14B-Instruct-AWQ`, `-GPTQ-Int8`, `-GPTQ-Int4`, plus vLLM online FP8 | Official checkpoints, no self-quantization needed |

If a newer family with official quantized checkpoints is the better choice when you start, swap it in. Do that before project 01, never midway.

## Shared harness (`common/`, built once)

| Component | Purpose |
|---|---|
| `loadgen` | Reused from [llm-inference-gateway](https://github.com/Prafful-Vyas/llm-inference-gateway) (`bench/loadgen.py`): streaming TTFT, time per output token (TPOT), throughput, cost. **Add an open-loop mode** (Poisson arrivals at a fixed request rate), which projects 06 and 09 need. Closed-loop concurrency hides queueing. |
| `workloads/` | Deterministic prompt sets with fixed seeds: short chat, long-context, shared-prefix and unique-prefix, a realistic mix (see 09). Saved as JSONL so every run replays the same prompts. |
| `run_meta.py` | Captures with every result: git SHA, vLLM version, the exact `vllm serve` command, GPU model, driver, CUDA version, GPU $/hour, model revision hash, start and end time. |
| `gpu_sampler.py` | Samples `nvidia-smi --query-gpu=utilization.gpu,memory.used,power.draw` every second to CSV (DCGM exporter in 07). |
| `results/` | One JSON per run (schema in `common/RESULTS_SCHEMA.md`). Plots come only from these files. |
| Cross-check | Run `vllm bench serve` once per project on the same workload. If its numbers disagree with loadgen's by more than 10%, find out why before publishing. |

**Measurement rules (all projects):**
- Run 2 warm-up requests before measuring.
- Do at least 3 repeats per configuration and report the median (plus min–max).
- Use greedy decoding (`temperature=0`), and `ignore_eos` with a fixed `max_tokens` for throughput runs.
- Change one variable at a time and record the full config.
- Keep failed runs and explain them in the README, because they are part of the story. Example: the CI vLLM run that failed because of CPU binding in llm-inference-gateway.

## How this relates to `llm-inference-gateway`

That repo already has an OpenAI-compatible gateway with rule-based routing, failover, circuit breakers, admission control, Prometheus metrics and a load generator, benchmarked against vLLM on CPU. In this lab:

- **01, 02, 03, 06 and 07** are pure serving-engine experiments. They live here and use the gateway only as the load generator.
- **04, 05, 08 and 09** extend the gateway (routing logs, metering, escalation adapter) and keep their experiment configs and reports here.

The result is two strong repos rather than nine thin ones.
