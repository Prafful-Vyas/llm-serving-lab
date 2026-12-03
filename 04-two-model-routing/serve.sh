# Both models on one L40S, started one after the other (each profiles free memory at startup).
vllm serve Qwen/Qwen2.5-3B-Instruct  --port 8001 --gpu-memory-utilization 0.25 --max-model-len 8192 --enable-prefix-caching --enable-prompt-tokens-details &
until curl -sf localhost:8001/v1/models >/dev/null; do sleep 5; done
vllm serve Qwen/Qwen2.5-14B-Instruct --port 8002 --gpu-memory-utilization 0.65 --max-model-len 8192 --enable-prefix-caching --enable-prompt-tokens-details &
until curl -sf localhost:8002/v1/models >/dev/null; do sleep 5; done
