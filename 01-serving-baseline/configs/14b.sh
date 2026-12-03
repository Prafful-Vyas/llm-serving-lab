vllm serve Qwen/Qwen2.5-14B-Instruct --dtype bfloat16 --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 128 --no-enable-prefix-caching --port 8000
