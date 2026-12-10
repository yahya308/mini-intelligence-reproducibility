#!/usr/bin/env bash
# Full view with dynamic GC and cap 2048 (rows > 2048 tokens become checkpointed singleton micro-batches); logical batch 32 check.
cd "$(dirname "$0")"
PY="<LOCAL_WORKSPACE>/adaptive-llm-routing/.venv/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1
run() { local name=$1; shift; echo "=== $name $(date +%T)"; "$PY" -X utf8 finetune_bench.py "$@" > "out/ft_$name.log" 2>&1; echo "=== $name exit $? $(date +%T)"; }
Q="--maxb 2 --max-tokens 8192"
run lora_gc2_full --mode lora --gc 2 --lengths 2602,4096 --caps 2048 $Q --tag full
run lora_gc2_bf16base_full --mode lora --gc 2 --base-bf16 1 --lengths 2602 --caps 2048 $Q --tag full
run lora_gc2_logical32 --mode lora --gc 2 --lengths 425,2602 --caps 2048 --logical 32 $Q --tag logical32
run lora_gc0_full --mode lora --gc 0 --lengths 2602 --caps 2048 --maxb 1 --tag full
echo "=== ALL DONE"
