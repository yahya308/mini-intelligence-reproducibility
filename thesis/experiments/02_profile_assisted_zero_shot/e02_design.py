"""E02 tasarimi: Laya sorulari ve profil -> model eslemesi.

run.py (Laya cikarimi) ve evaluate.py (puanlama) ayni tanimlari buradan kullanir.
Buradaki hicbir sey LLMRouterBench skorlarindan turetilmedi.
"""

import json
import random
from fractions import Fraction
from pathlib import Path

PROFILES_JSON = Path(__file__).resolve().parent / "config" / "model_profiles.json"


# ============================================================
# E02a - SORU TURU (iki asamali routing'in 1. asamasi)
#
# Genel gorev turleri; dataset adlari degil. Secenekler kisa tutuldu ki
# head_max_len=192 butcesine kesilmeden sigsin (run.py kontrol eder).
# ============================================================

TASK_INSTRUCTIONS = (
    "What kind of task is the user's query? "
    "Do not solve it; only classify it."
)

TASK_TYPES = {
    "math": "a mathematics problem",
    "code": "writing or fixing program code",
    "medical": "a medicine or health question",
    "finance": "a finance or accounting question",
    "science": "a natural science question",
    "logic": "a logic puzzle or rule-following task",
    "emotion": "recognizing emotions in a dialogue",
    "general": "a general knowledge question",
}

# Secenek sirasi yanliligini olcmek icin: None = yukaridaki sira,
# digerleri random.Random(seed).shuffle ile karistirilmis sira.
ORDER_SEEDS = [None, 1, 2]


def task_type_order(seed):
    order = list(TASK_TYPES)

    if seed is not None:
        random.Random(seed).shuffle(order)

    return order


# ============================================================
# E02a - TUR -> MODEL (iki asamali routing'in 2. asamasi)
#
# Yalnizca model_profiles.json'daki capability_tags kullanilir.
# Kural: bir modelin tur icin uygunlugu = turle eslesen etiket sayisi /
# modelin toplam etiket sayisi (uzman modeller one cikar). En yuksek
# degerdeki modellerin hepsi aday kalir; puanlamada adaylardan esit
# olasilikla secilmis gibi ortalama skor kullanilir (keyfi esitlik bozma yok).
# ============================================================

CATEGORY_TAGS = {
    "math": {"math"},
    "code": {"code", "code_reasoning", "debugging", "software_engineering"},
    "medical": {"medical", "biomedicine", "clinical_knowledge"},
    "finance": {"finance"},
    "science": {"science", "stem", "chemistry", "biology"},
    "logic": {"logic", "reasoning"},
    "emotion": {"chat"},
    "general": {"general", "knowledge"},
}


def profile_candidates(profiles, models):
    table = {}

    for category, tags in CATEGORY_TAGS.items():
        fit = {
            m: Fraction(
                len(tags & set(profiles[m]["capability_tags"])),
                len(profiles[m]["capability_tags"]),
            )
            for m in models
        }

        best = max(fit.values())

        table[category] = (
            sorted(m for m, v in fit.items() if v == best)
            if best > 0
            else list(models)
        )

    return table


# ============================================================
# E02b - MODEL BASINA EVET/HAYIR
#
# Her model icin ayri bir noul sorusu: model adi + resmi profil.
# En yuksek P(evet) alan model secilir.
# ============================================================

FIT_INSTRUCTIONS = (
    "Model: {name}. Profile: {profile} "
    "Is this model well suited to answer the user's query correctly?"
)


def fit_questions(profiles, models):
    return {
        f"fit_{i:02d}": {
            "type": "noul",
            "instructions": FIT_INSTRUCTIONS.format(
                name=m,
                profile=profiles[m]["routing_description"],
            ),
        }
        for i, m in enumerate(models)
    }


def load_profiles():
    with open(PROFILES_JSON, "r", encoding="utf-8") as f:
        return json.load(f)["models"]
