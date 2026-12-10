#!/usr/bin/env bash
# Sequential fine-tuning cost measurements (one GPU process at a time).
cd "$(dirname "$0")"
PY="<LOCAL_WORKSPACE>/adaptive-llm-routing/.venv/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1
run() { local name=$1; shift; echo "=== $name $(date +%T)"; "$PY" -X utf8 finetune_bench.py "$@" > "out/ft_$name.log" 2>&1; echo "=== $name exit $? $(date +%T)"; }
run lora_gc1 --mode lora --gc 1 --lengths 425,512,1024,2048,2602,4096
run lora_gc0 --mode lora --gc 0 --lengths 425,512,1024,2048,2602,4096
run lora_gc1_bf16base --mode lora --gc 1 --base-bf16 1 --lengths 425,1024,2602
run full32_gc1 --mode full32 --gc 1 --lengths 425,512 --maxb 32
run full32ne_gc1 --mode full32ne --gc 1 --lengths 512 --maxb 32
run full16_gc1 --mode full16 --gc 1 --lengths 425,512 --maxb 32
run full16_gc0 --mode full16 --gc 0 --lengths 512 --maxb 32
echo "=== ALL DONE"
