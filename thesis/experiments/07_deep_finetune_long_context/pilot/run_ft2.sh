#!/usr/bin/env bash
# Follow-up: small token caps with GC on, dynamic GC (only micro-batches > 2048 padded tokens), bf16 frozen base.
cd "$(dirname "$0")"
PY="<LOCAL_WORKSPACE>/adaptive-llm-routing/.venv/Scripts/python.exe"
export PYTHONDONTWRITEBYTECODE=1
run() { local name=$1; shift; echo "=== $name $(date +%T)"; "$PY" -X utf8 finetune_bench.py "$@" > "out/ft_$name.log" 2>&1; echo "=== $name exit $? $(date +%T)"; }
Q="--maxb 8 --max-tokens 16384"
run lora_gc1_smallcaps --mode lora --gc 1 --lengths 425,1024,2602 --caps 2048,4096 $Q --tag smallcaps
run lora_gc2 --mode lora --gc 2 --lengths 425,1024,2048,2602,4096 --caps 2048 $Q
run lora_gc2_bf16base --mode lora --gc 2 --base-bf16 1 --lengths 425,1024,2048,2602,4096 --caps 2048,3072 $Q
run lora_gc0_bf16base --mode lora --gc 0 --base-bf16 1 --lengths 425,1024,2602 --caps 2048,3072,4096 $Q
echo "=== ALL DONE"
