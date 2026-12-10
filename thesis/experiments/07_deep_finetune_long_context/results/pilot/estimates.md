Totals over 7 runs: fit 52757, validation 9308, test 19474 queries; +30 s per run.

| config | view | best cap | train samples/s | eval samples/s | 1 official epoch (6.8k fit + 1.2k val) | 7 runs x 3 ep | x 5 ep | x 8 ep |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LoRA r16 all layers, GC on, fp32 base, auto cap (largest fitting) | 423 head+tail | 13600 | 17.5 | 66.6 | 6.8 min | 2.76 h | 4.51 h | 7.14 h |
| LoRA r16 all layers, GC on, fp32 base, auto cap (largest fitting) | 1022 | 16384 | 11.4 | 40.3 | 10.5 min | 4.25 h | 6.95 h | 11.00 h |
| LoRA r16 all layers, GC on, fp32 base, auto cap (largest fitting) | 2046 | 16384 | 10.4 | 37.5 | 11.5 min | 4.64 h | 7.60 h | 12.04 h |
| LoRA r16 all layers, GC on, fp32 base, auto cap (largest fitting) | full (no truncation; max 2600) | 16384 | 10.4 | 36.2 | 11.5 min | 4.63 h | 7.58 h | 12.01 h |
| LoRA r16, GC on, fp32 base, cap 2048/4096 | 423 head+tail | 2048 | 20.7 | 66.2 | 5.8 min | 2.38 h | 3.87 h | 6.12 h |
| LoRA r16, GC on, fp32 base, cap 2048/4096 | 1022 | 2048 | 13.8 | 40.9 | 8.8 min | 3.58 h | 5.83 h | 9.22 h |
| LoRA r16, GC on, fp32 base, cap 2048/4096 | full (no truncation; max 2600) | 4096 | 11.8 | 36.7 | 10.2 min | 4.15 h | 6.78 h | 10.72 h |
| LoRA r16, GC on, bf16 base, best cap | 423 head+tail | 2048 | 21.7 | 69.7 | 5.5 min | 2.27 h | 3.69 h | 5.82 h |
| LoRA r16, GC on, bf16 base, best cap | 1022 | 2048 | 14.7 | 43.1 | 8.2 min | 3.36 h | 5.47 h | 8.65 h |
| LoRA r16, GC on, bf16 base, best cap | full (no truncation; max 2600) | 4096 | 12.0 | 38.4 | 10.0 min | 4.05 h | 6.62 h | 10.47 h |
| LoRA r16, GC off, fp32 base, cap ~2k (VRAM edge at full view) | 423 head+tail | 2048 | 30.5 | 63.0 | 4.1 min | 1.71 h | 2.75 h | 4.32 h |
| LoRA r16, GC off, fp32 base, cap ~2k (VRAM edge at full view) | 1022 | 2048 | 20.3 | 41.5 | 6.1 min | 2.54 h | 4.11 h | 6.47 h |
| LoRA r16, GC off, fp32 base, cap ~2k (VRAM edge at full view) | 2046 | 2048 | 18.2 | 36.6 | 6.8 min | 2.84 h | 4.59 h | 7.23 h |
| LoRA r16, GC off, fp32 base, cap ~2k (VRAM edge at full view) | full (no truncation; max 2600) | 2048 | 18.6 | 36.5 | 6.7 min | 2.78 h | 4.50 h | 7.08 h |
| LoRA r16, GC off, bf16 base, best cap | 423 head+tail | 2048 | 32.0 | 69.9 | 3.8 min | 1.62 h | 2.61 h | 4.10 h |
| LoRA r16, GC off, bf16 base, best cap | 1022 | 2048 | 21.0 | 40.1 | 5.9 min | 2.48 h | 4.00 h | 6.29 h |
| LoRA r16, GC off, bf16 base, best cap | full (no truncation; max 2600) | 3072 | 15.6 | 36.7 | 7.9 min | 3.24 h | 5.27 h | 8.30 h |
| LoRA r16, dynamic GC (>2048 padded tokens), fp32 base, cap 2048 | 423 head+tail | 2048 | 31.0 | 66.0 | 4.0 min | 1.68 h | 2.70 h | 4.24 h |
| LoRA r16, dynamic GC (>2048 padded tokens), fp32 base, cap 2048 | 1022 | 2048 | 20.5 | 41.4 | 6.0 min | 2.52 h | 4.07 h | 6.40 h |
| LoRA r16, dynamic GC (>2048 padded tokens), fp32 base, cap 2048 | 2046 | 2048 | 18.5 | 37.4 | 6.7 min | 2.79 h | 4.51 h | 7.09 h |
| LoRA r16, dynamic GC (>2048 padded tokens), fp32 base, cap 2048 | full (no truncation; max 2600) | 2048 | 18.1 | 35.9 | 6.9 min | 2.86 h | 4.62 h | 7.27 h |
| LoRA r16, dynamic GC, fp32 base, cap 2048, logical batch 32 | 423 head+tail | 2048 | 30.8 | 65.0 | 4.0 min | 1.69 h | 2.72 h | 4.27 h |
| LoRA r16, dynamic GC, fp32 base, cap 2048, logical batch 32 | full (no truncation; max 2600) | 2048 | 18.4 | 36.7 | 6.7 min | 2.81 h | 4.55 h | 7.16 h |
| LoRA r16, dynamic GC, bf16 base, best cap | 423 head+tail | 2048 | 31.5 | 69.0 | 3.9 min | 1.64 h | 2.65 h | 4.16 h |
| LoRA r16, dynamic GC, bf16 base, best cap | 1022 | 2048 | 20.9 | 42.0 | 5.9 min | 2.48 h | 4.00 h | 6.30 h |
| LoRA r16, dynamic GC, bf16 base, best cap | 2046 | 2048 | 19.4 | 38.9 | 6.4 min | 2.67 h | 4.31 h | 6.78 h |
| LoRA r16, dynamic GC, bf16 base, best cap | full (no truncation; max 2600) | 2048 | 18.5 | 37.6 | 6.7 min | 2.78 h | 4.50 h | 7.07 h |
| Full FT pure bf16 (no fp32 master), GC on | 423 head+tail | 2048 | 22.4 | 92.3 | 5.3 min | 2.16 h | 3.53 h | 5.58 h |
| Full FT fp32 master + fp32 AdamW, GC on | 423 head+tail | 8192 | 19.2 | 82.9 | 6.2 min | 2.51 h | 4.10 h | 6.49 h |

Frozen arm (extract 12,639 unique inputs once, batch 8, then E06 head training ~47 s for 7x2 arms):

| budget | extraction | total incl. head training |
|---|---:|---:|
| 423 | 2.5 min | 3.3 min |
| 1022 | 3.9 min | 4.7 min |
| 2046 | 4.2 min | 5.0 min |
| 2600 | 4.1 min | 4.8 min |
