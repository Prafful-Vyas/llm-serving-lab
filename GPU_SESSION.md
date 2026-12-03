# Running the lab on a rented GPU

Everything below runs on one **NVIDIA L40S 48 GB** Linux box (Ubuntu 22.04+, CUDA driver ≥ 12.4). The order follows the README. Each project writes `NN-*/results/*.json`; commit those files, never edit them by hand, and build `REPORT.md` from them.

## 0. Setup (≈ 20 min, once per box)

```bash
git clone https://github.com/Prafful-Vyas/llm-serving-lab && git clone https://github.com/Prafful-Vyas/llm-inference-gateway
cd llm-serving-lab
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt -r ../llm-inference-gateway/requirements.txt "vllm==0.34.0"
export GPU_USD_PER_HOUR=<the price you are paying>     # stored in every result
export HF_HOME=/workspace/hf                           # persistent volume: weights survive the session
huggingface-cli download Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-3B-Instruct \
    Qwen/Qwen2.5-14B-Instruct-AWQ Qwen/Qwen2.5-14B-Instruct-GPTQ-Int8 Qwen/Qwen2.5-14B-Instruct-GPTQ-Int4
nvidia-smi && vllm --version
```

Start the dashboards first, so every later run is observed (project 07):

```bash
cd 07-observability-dashboard && docker compose --profile gpu up -d && cd ..   # Grafana :3000, Prometheus :9090
```

## 1. Session A: single model (≈ 8 GPU h)

```bash
# 01: start the engine, then sweep (repeat with configs/7b.sh)
bash 01-serving-baseline/configs/14b.sh > logs/14b.log 2>&1 &
python 01-serving-baseline/run.py --root http://127.0.0.1:8000 --model Qwen/Qwen2.5-14B-Instruct --label 14B-bf16 \
    --server-cmd "$(cat 01-serving-baseline/configs/14b.sh)" --server-log logs/14b.log --gpu-usd-per-hour $GPU_USD_PER_HOUR
kill %1
# 03: the runner starts and stops the engine itself (A off / B on)
python 03-prefix-caching/run.py --model Qwen/Qwen2.5-14B-Instruct --gpu-usd-per-hour $GPU_USD_PER_HOUR
# 02: one engine per variant (pip install lm-eval to add MMLU via --lm-eval-tasks)
python 02-quantization-comparison/run.py --gpu-usd-per-hour $GPU_USD_PER_HOUR
# 06: tuning ramps (one flag per config), then spike and soak at the measured knee
python 06-load-stress-test/run.py tune --model Qwen/Qwen2.5-14B-Instruct --gpu-usd-per-hour $GPU_USD_PER_HOUR
python 06-load-stress-test/run.py spike --root http://127.0.0.1:8000 --model Qwen/Qwen2.5-14B-Instruct --knee <knee>
python 06-load-stress-test/run.py soak  --root http://127.0.0.1:8000 --model Qwen/Qwen2.5-14B-Instruct --knee <knee>
for p in 01-serving-baseline 03-prefix-caching 02-quantization-comparison 06-load-stress-test; do python $p/report.py; done
```

## 2. Session B: two models + gateway (≈ 10 GPU h)

```bash
bash 04-two-model-routing/serve.sh                                     # 3B :8001, 14B :8002
python 04-two-model-routing/run.py --small-url http://127.0.0.1:8001 --small-model Qwen/Qwen2.5-3B-Instruct \
    --large-url http://127.0.0.1:8002 --large-model Qwen/Qwen2.5-14B-Instruct --gpu-usd-per-hour $GPU_USD_PER_HOUR
pkill -f "vllm serve"                                                  # 05 and 09 start their own engines
python 05-cost-per-token/run.py --busy-rate <0.7×knee> --quiet-rate <0.15×knee> --gpu-usd-per-hour $GPU_USD_PER_HOUR
python 05-cost-per-token/report.py --saturated-tok-s <best tok/s from 01> --prefill-tok-s <01> --decode-tok-s <01> \
    --api-price "claude-opus-5-5:4:20:<date checked>:Anthropic pricing page"
```

## 3. Escalation and the long run

```bash
export ANTHROPIC_API_KEY=...        # only now; the ledger caps total spend at $4.90 + $0.10 (cap test)
bash 04-two-model-routing/serve.sh
python 08-hybrid-escalation/run.py --small-url http://127.0.0.1:8001 --small-model Qwen/Qwen2.5-3B-Instruct \
    --large-url http://127.0.0.1:8002 --large-model Qwen/Qwen2.5-14B-Instruct --allow-spend
pkill -f "vllm serve"
python 09-mini-control-plane/run.py --knee <knee> --hours 3.5 --gpu-usd-per-hour $GPU_USD_PER_HOUR --allow-spend
python 07-observability-dashboard/alerts_evidence.py --watch 14400 &   # alert evidence during the long run
for p in 04-two-model-routing 08-hybrid-escalation 09-mini-control-plane; do python $p/report.py; done
```

## Before you shut the box down

- `git add */results/*.json */REPORT.md */charts && git commit && git push`. Results not pushed are lost with the box.
- Export Grafana screenshots for the 07 and 09 READMEs.
- Stop the instance. Keep the volume only if another session is planned.

## If something fails

- **Engine won't start:** the runners print the engine log path (`results/logs/`). Two engines on one GPU must start one after the other, which `serve.sh` does.
- **Metric names missing from `/metrics`:** add them to `common/metrics_scrape.py` CANDIDATES and to `07-observability-dashboard/METRICS.md`. The tests enforce that both lists stay in sync with the dashboard.
- **Failed runs are kept and explained in the report, never deleted.** See the CPU-binding story in `llm-inference-gateway`'s README.
