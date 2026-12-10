"""Item 5: E07 GPU-time estimates from measured throughputs (out/finetune_*.json, out/frozen_bench_full.json).
Per run: epochs x (fit / train_sps + valid / eval_sps) + test / eval_sps + fixed overhead.
Run sizes are E06's exact fit/validation/test counts (5 official splits + LCB + ARC held out).
Throughputs come from 481 real split-42 fit prompts (proportional by dataset) -> per-sample cost
is representative of the fit/validation mix; test sets differ slightly (LCB longer, ARC shorter)."""
import json

from common import OUT, load_cache

c = load_cache()
runs = {k: dict(fit=len(v["fit"]), valid=len(v["valid"]), test=len(v["test"])) for k, v in c["parts"].items()}
FIT = sum(r["fit"] for r in runs.values())
VAL = sum(r["valid"] for r in runs.values())
TEST = sum(r["test"] for r in runs.values())
OVERHEAD_PER_RUN_S = 30  # encoder load (~10 s), tokenisation, checkpoint write; rounded up
VIEWS = {425: "423 head+tail", 1024: "1022", 2048: "2046", 2602: "full (no truncation; max 2600)"}
BUDGET_OF = {425: 423, 1024: 1022, 2048: 2046, 2602: 2600}
frozen = json.loads((OUT / "frozen_bench_full.json").read_text(encoding="utf-8"))
infer_frozen = {r["budget"]: r["all_unique"] / r["full_seconds"] for r in frozen["results"] if r["batch"] == 8}

CONFIGS = [  # (label, json tag)
    ("LoRA r16 all layers, GC on, fp32 base, auto cap (largest fitting)", "lora_gc1"),
    ("LoRA r16, GC on, fp32 base, cap 2048/4096", "lora_gc1_smallcaps"),
    ("LoRA r16, GC on, bf16 base, best cap", "lora_gc1_bf16base"),
    ("LoRA r16, GC off, fp32 base, cap ~2k (VRAM edge at full view)", "lora_gc0+lora_gc0_full"),
    ("LoRA r16, GC off, bf16 base, best cap", "lora_gc0_bf16base"),
    ("LoRA r16, dynamic GC (>2048 padded tokens), fp32 base, cap 2048", "lora_gc2+lora_gc2_full"),
    ("LoRA r16, dynamic GC, fp32 base, cap 2048, logical batch 32", "lora_gc2_logical32"),
    ("LoRA r16, dynamic GC, bf16 base, best cap", "lora_gc2_bf16base+lora_gc2_bf16base_full"),
    ("Full FT pure bf16 (no fp32 master), GC on", "full16_gc1"),
    ("Full FT pure bf16, GC off", "full16_gc0"),
    ("Full FT fp32 master + fp32 AdamW, GC on", "full32_gc1"),
    ("Full FT fp32 master, embeddings frozen, GC on", "full32ne_gc1"),
]
out = dict(runs=runs, totals=dict(fit=FIT, valid=VAL, test=TEST), overhead_per_run_s=OVERHEAD_PER_RUN_S, configs={})
lines = [f"Totals over 7 runs: fit {FIT}, validation {VAL}, test {TEST} queries; +{OVERHEAD_PER_RUN_S} s per run.", "",
         "| config | view | best cap | train samples/s | eval samples/s | 1 official epoch (6.8k fit + 1.2k val) | 7 runs x 3 ep | x 5 ep | x 8 ep |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
for label, tag in CONFIGS:
    fts = [json.loads((OUT / f"finetune_{t}.json").read_text(encoding="utf-8"))
           for t in tag.split("+") if (OUT / f"finetune_{t}.json").exists()]
    if not fts:
        continue
    ft = fts[0]
    best, evals = {}, {}
    for r in [r for f in fts for r in f["realistic"]]:
        if "samples_per_s" not in r:
            continue
        L = 2602 if r["L"] == 4096 else r["L"]  # no prompt exceeds 2600: 4096 realistic == full view
        if r.get("eval_samples_per_s"):
            evals[L] = max(evals.get(L, 0), r["eval_samples_per_s"])
        if L not in best or r["samples_per_s"] > best[L]["samples_per_s"]:
            best[L] = r
    for L, r in sorted(best.items()):
        if L not in VIEWS:
            continue
        tr = r["samples_per_s"]
        ev = evals.get(L) or infer_frozen[BUDGET_OF[L]]
        epoch = 6827 / tr + 1205 / ev
        tot = {E: (E * (FIT / tr + VAL / ev) + TEST / ev + 7 * OVERHEAD_PER_RUN_S) / 3600 for E in (3, 5, 8)}
        out["configs"].setdefault(tag, dict(label=label, trainable=ft["trainable_total"], views={}))["views"][VIEWS[L]] = dict(
            cap=r["token_cap"], train_sps=tr, eval_sps=ev, peak_alloc_gib=r["peak_alloc_gib"],
            peak_reserved_gib=r["peak_reserved_gib"], epoch_official_s=epoch, hours_7runs=tot)
        lines.append(f"| {label} | {VIEWS[L]} | {r['token_cap']} | {tr:.1f} | {ev:.1f} | {epoch/60:.1f} min | "
                     f"{tot[3]:.2f} h | {tot[5]:.2f} h | {tot[8]:.2f} h |")
lines += ["", "Frozen arm (extract 12,639 unique inputs once, batch 8, then E06 head training ~47 s for 7x2 arms):", "",
          "| budget | extraction | total incl. head training |", "|---|---:|---:|"]
for r in frozen["results"]:
    if r["batch"] == 8:
        lines.append(f"| {r['budget']} | {r['full_seconds']/60:.1f} min | {(r['full_seconds'] + 47)/60:.1f} min |")
        out.setdefault("frozen", {})[r["budget"]] = dict(extract_s=r["full_seconds"], peak_gib=r["full_peak_gib"])
(OUT / "estimates.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
(OUT / "estimates.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("\n".join(lines))
