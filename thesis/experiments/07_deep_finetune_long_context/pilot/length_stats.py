"""Item 2: Laya-token length distribution (no specials) and truncation fractions per budget."""
import numpy as np

from common import OUT, load_cache, write_json

BUDGETS = [423, 1022, 2046, 4094, 8190]
PCTS = [50, 75, 90, 95, 99]
c = load_cache()
lengths = np.array([len(x) for x in c["ids"]])
ds = c["dataset_id"]
# Unique encoder inputs (E06 dedups 12,653 -> 12,639 at 423 view); count unique full prompts too.
groups = {"ALL_11481 (15 bench datasets)": ds != "arcc", "arcc (ARC-Challenge)": ds == "arcc",
          "ALL_12653": np.ones(len(ds), bool)}
for d in sorted(set(ds)):
    groups[d] = ds == d


def row(mask):
    L = lengths[mask]
    r = dict(n=int(mask.sum()), mean=float(L.mean()), min=int(L.min()),
             **{f"p{p}": float(np.percentile(L, p)) for p in PCTS}, max=int(L.max()))
    for b in BUDGETS:
        r[f"trunc@{b}"] = float((L > b).mean())
        r[f"n_trunc@{b}"] = int((L > b).sum())
    # Share of all tokens kept at each budget (how much text the encoder sees)
    for b in BUDGETS:
        r[f"tok_kept@{b}"] = float(np.minimum(L, b).sum() / L.sum())
    return r


table = {k: row(m) for k, m in groups.items()}
# Per official fit set (training queries the deep runs touch every epoch): mean padded length
fit_stats = {}
for label, p in c["parts"].items():
    L = lengths[p["fit"]]
    fit_stats[label] = {f"mean_len@{b}": float(np.minimum(L, b).mean() + 2) for b in BUDGETS}
    fit_stats[label].update({f"sum_sq@{b}": float(((np.minimum(L, b) + 2) ** 2).sum()) for b in BUDGETS})
    fit_stats[label]["n_fit"] = int(len(L))
write_json("length_stats.json", dict(table=table, fit_stats=fit_stats, budgets=BUDGETS))

lines = ["| dataset | n | p50 | p75 | p90 | p95 | p99 | max | >423 | >1022 | >2046 | >4094 | >8190 |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for k, r in table.items():
    lines.append(f"| {k} | {r['n']} | {r['p50']:.0f} | {r['p75']:.0f} | {r['p90']:.0f} | {r['p95']:.0f} | "
                 f"{r['p99']:.0f} | {r['max']} | " + " | ".join(
                     f"{100*r[f'trunc@{b}']:.1f}% ({r[f'n_trunc@{b}']})" for b in BUDGETS) + " |")
lines += ["", "Token share kept (sum min(L,b) / sum L):", "| dataset | " + " | ".join(map(str, BUDGETS)) + " |",
          "|---|" + "---:|" * len(BUDGETS)]
for k, r in table.items():
    lines.append(f"| {k} | " + " | ".join(f"{100*r[f'tok_kept@{b}']:.1f}%" for b in BUDGETS) + " |")
(OUT / "length_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(fit_stats)
