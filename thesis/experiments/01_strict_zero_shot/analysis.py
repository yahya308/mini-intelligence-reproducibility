"""E01 sonradan yapilan analizler (CPU, GPU gerektirmez).

E01 calistiktan sonra yapilan ve E02 tasarimini belirleyen analizleri
yeniden uretir:
  - Laya'nin 20 model seceneginden gercekte ne gordugu (head_max_len kesilmesi)
  - Sorgu metinlerinin ne kadarinin kesildigi
  - Laya - Random farki icin eslestirilmis bootstrap guven araligi
  - Guven skorlarinin dogrulukla iliskisi
  - Dataset bazinda en cok secilen model ve secimin dataset'e bagimliligi

Kullanim:
  python -X utf8 analysis.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXPERIMENT_DIR.parents[2]

sys.path.insert(0, str(REPO_ROOT / "thesis"))

from shared.benchmark import (
    KEY,
    build_routing_frame,
    candidate_models,
    load_records,
    require_utf8_mode,
)

require_utf8_mode("analysis.py")

from huggingface_hub import snapshot_download
from laya.common import build_sequence
from sklearn.metrics import normalized_mutual_info_score
from transformers import AutoTokenizer

PER_QUERY_CSV = EXPERIMENT_DIR / "artifacts" / "per_query.csv"
OUTPUT_JSON = EXPERIMENT_DIR / "results" / "post_hoc_analysis.json"

BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0

# run.py ile ayni ayarlar ve soru.
MAX_LEN = 512
HEAD_MAX_LEN = 192

INSTRUCTIONS = (
    "Select the language model that is most likely "
    "to answer the user's query correctly. "
    "Do not solve the query. "
    "Choose only the best model for this query."
)


def main():
    models = candidate_models()
    model_options = {chr(ord("A") + i): m for i, m in enumerate(models)}

    # ---------------- Laya'nin gordugu secenekler ----------------
    snapshot = snapshot_download(
        "convaiinnovations/laya",
        allow_patterns=["tokenizer/*"],
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(Path(snapshot) / "tokenizer")

    question = {"t": "choice", "ins": INSTRUCTIONS, "crit": model_options}
    ids, markers = build_sequence(tok, "", question, MAX_LEN, HEAD_MAX_LEN)

    # [CLS] talimat [SEP] [MASK] secenek ... [SEP] state [SEP]
    first_sep = ids.index(tok.sep_token_id)
    options_end = ids.index(tok.sep_token_id, markers[-1])
    bounds = markers + [options_end]

    seen = {
        key: tok.decode(ids[bounds[i] + 1:bounds[i + 1]]).strip()
        for i, key in enumerate(model_options)
    }
    full_tokens = {
        key: len(tok(" %s: %s" % (key, name), add_special_tokens=False)["input_ids"])
        for key, name in model_options.items()
    }

    prefix_len = options_end + 1
    query_room = max(0, MAX_LEN - prefix_len - 1)

    # ---------------- Sorgu kesilmesi ----------------
    _, records = load_records()
    frame = build_routing_frame(records, models)
    del records

    query_tokens = pd.Series(
        [len(x) for x in tok(frame["prompt"].astype(str).tolist(), add_special_tokens=False)["input_ids"]]
    )
    truncated = query_tokens > query_room

    by_dataset_trunc = (
        pd.DataFrame({"dataset_id": frame["dataset_id"], "tokens": query_tokens, "truncated": truncated})
        .groupby("dataset_id")
        .agg(median_tokens=("tokens", "median"), truncated_share=("truncated", "mean"))
    )

    # ---------------- E01 sonuclari ----------------
    df = frame[KEY + models].merge(
        pd.read_csv(PER_QUERY_CSV)[KEY + ["laya_model", "laya_score", "laya_confidence", "laya_answer_confidence"]],
        on=KEY,
        validate="one_to_one",
    )

    S = df[models].to_numpy()
    random_expected = S.mean(axis=1)
    diff = df["laya_score"].to_numpy() - random_expected

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(BOOTSTRAP_SAMPLES)]

    solved_by = (S > 0).sum(axis=1)

    top_choice = (
        pd.crosstab(df["dataset_id"], df["laya_model"], normalize="index")
        .apply(lambda r: {"model": r.idxmax(), "share": round(float(r.max()), 4)}, axis=1)
    )

    summary = {
        "option_truncation": {
            "head_max_len": HEAD_MAX_LEN,
            "full_option_tokens_total": int(sum(full_tokens.values()) + len(full_tokens)),
            "instruction_tokens_kept": first_sep - 1,
            "seen_by_laya": {f"{k}: {model_options[k]}": seen[k] for k in model_options},
            "indistinguishable_groups": [
                sorted(f"{k}: {model_options[k]}" for k in model_options if seen[k].split(":", 1)[1].strip() == text)
                for text in sorted({v.split(":", 1)[1].strip() for v in seen.values()})
                if sum(v.split(":", 1)[1].strip() == text for v in seen.values()) > 1
            ],
        },
        "query_truncation": {
            "query_token_room": query_room,
            "truncated_share": float(truncated.mean()),
            "median_query_tokens": float(query_tokens.median()),
            "by_dataset": by_dataset_trunc.round(4).to_dict(orient="index"),
        },
        "laya_minus_random": {
            "mean": float(diff.mean()),
            "ci95": [float(x) for x in np.percentile(boots, [2.5, 97.5])],
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
        },
        "confidence_correlation_with_score": {
            "laya_confidence": float(df["laya_confidence"].corr(df["laya_score"])),
            "laya_answer_confidence": float(df["laya_answer_confidence"].corr(df["laya_score"])),
        },
        "query_difficulty": {
            "no_model_solves": float((solved_by == 0).mean()),
            "all_models_solve": float((solved_by == len(models)).mean()),
            "solved_by_1_to_3_models": float(((solved_by >= 1) & (solved_by <= 3)).mean()),
        },
        "choice_dataset_nmi": float(normalized_mutual_info_score(df["dataset_id"], df["laya_model"])),
        "top_choice_by_dataset": top_choice.to_dict(),
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\nKaydedildi:", OUTPUT_JSON.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
