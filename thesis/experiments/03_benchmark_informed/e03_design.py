"""E03 tasarimi: tur -> model tablosunu egitim bolmesinden ogrenen karar katmani.

Ilk asama (Laya'ya sorulan tur sorusu) E02a ile birebir aynidir ve
e02_design.py'den alinir. E03'te degisen yalnizca ikinci asamadir:

  Fikir 1  Tablo, Laya'nin EGITIM sorgularinda tahmin ettigi ture gore
           ogrenilir: "Laya'nin X dedigi egitim sorularinda en dogru model
           hangisi?" Dataset etiketi kullanilmaz; Laya'nin hatalari tabloya
           yansir ve telafi edilir.
  Fikir 2  Yumusak karar: tek bir ture kesin karar vermek yerine, Laya'nin tur
           olasiliklariyla agirliklandirilmis beklenen dogrulugu en yuksek
           model secilir.
  Fikir 3  Guvenli geri donus: bir tur icin uzman model, egitim bolmesinin
           icinde yapilan 5 katli capraz dogrulamada en iyi tek modelden
           (Best Single) daha iyi cikmazsa ya da turun egitim ornegi N_MIN'den
           azsa, o turde Best Single kullanilir.

Test bolmesi hicbir karar icin kullanilmaz.
"""

import sys
from pathlib import Path

import numpy as np

E02_DIR = Path(__file__).resolve().parents[1] / "02_profile_assisted_zero_shot"
sys.path.insert(0, str(E02_DIR))

# E02a'nin Laya sorusu ve profil tablosu (karsilastirma icin) birebir ayni.
from e02_design import (  # noqa: E402
    ORDER_SEEDS,
    TASK_INSTRUCTIONS,
    TASK_TYPES,
    load_profiles,
    profile_candidates,
    task_type_order,
)

TYPES = list(TASK_TYPES)

# Fikir 3: onceden belirlenmis sabitler (test sonucuna gore ayarlanmadi).
N_MIN = 30
CV_FOLDS = 5

# Ana sonuc, deney calismadan once 1+2+3 olarak belirlendi; digerleri ablasyon.
VARIANTS = {
    "e03_1_hard": {"soft": False, "gated": False},
    "e03_12_soft": {"soft": True, "gated": False},
    "e03_13_hard_gated": {"soft": False, "gated": True},
    "e03_123_soft_gated": {"soft": True, "gated": True},
}
MAIN_VARIANT = "e03_123_soft_gated"

# Yalnizca analiz icin (E02 evaluate.py ile ayni): dataset'in beklenen gorev
# turu. Laya'ya ve E03'un kararina verilmez; "tur kusursuz bilinseydi"
# tavanini olcmek icin kullanilir.
DATASET_TASK_TYPE = {
    "aime": "math",
    "math500": "math",
    "mathbench": "math",
    "humaneval": "code",
    "mbpp": "code",
    "livecodebench": "code",
    "medqa": "medical",
    "finqa": "finance",
    "gpqa": "science",
    "kandk": "logic",
    "korbench": "logic",
    "bbh": "logic",
    "emorynlp": "emotion",
    "meld": "emotion",
    "mmlupro": "general",
}


def task_question(order):
    """E02a run.py ile ayni soru."""
    return {
        "task_type": {
            "type": "choice",
            "instructions": TASK_INSTRUCTIONS,
            "criteria": {k: TASK_TYPES[k] for k in order},
        }
    }


# ============================================================
# KARAR KATMANI
# ============================================================

def choose(values, best):
    """Satir bazinda en yuksek degerli model; esitlikte Best Single tercih edilir."""
    values = np.array(values, dtype=float)
    values[..., best] += 1e-9

    return values.argmax(axis=-1)


def fit_table(S, groups, mask, n_groups):
    """mask'teki sorgulardan grup -> model dogruluk tablosu (Fikir 1).

    Egitimde hic ornegi olmayan gruplar genel ortalamayi alir.
    """
    A_glob = S[mask].mean(axis=0)
    best = int(A_glob.argmax())

    n = np.bincount(groups[mask], minlength=n_groups)
    sums = np.zeros((n_groups, S.shape[1]))
    np.add.at(sums, groups[mask], S[mask])

    A = np.where(
        n[:, None] > 0,
        sums / np.maximum(n, 1)[:, None],
        A_glob,
    )

    return A, n, A_glob, best


def cross_validated_gate(S, groups, train_idx, n_groups, seed):
    """Fikir 3: uzman model, egitim icinde capraz dogrulamada Best Single'i geciyor mu?

    Egitim sorgulari CV_FOLDS parcaya bolunur. Her parcada tablo kalan
    parcalardan ogrenilir ve ayrilan parcada "tura gore uzman model" ile
    "Best Single" karsilastirilir. Tur, yeterli ornegi varsa ve uzman model
    toplamda daha fazla dogru cevap verdiyse gecer.
    """
    perm = np.random.default_rng(seed).permutation(train_idx)

    specialist = np.zeros(n_groups)
    single = np.zeros(n_groups)

    for f in range(CV_FOLDS):
        held = perm[f::CV_FOLDS]

        fit_mask = np.zeros(len(S), dtype=bool)
        fit_mask[train_idx] = True
        fit_mask[held] = False

        A, _, _, best = fit_table(S, groups, fit_mask, n_groups)
        choice = choose(A[groups[held]], best)

        specialist += np.bincount(groups[held], weights=S[held, choice], minlength=n_groups)
        single += np.bincount(groups[held], weights=S[held, best], minlength=n_groups)

    n = np.bincount(groups[train_idx], minlength=n_groups)
    gate = (n >= N_MIN) & (specialist > single)
    cv_gain = (specialist - single) / np.maximum(n, 1)

    return gate, cv_gain


def learn_router(S, groups, train_mask, n_groups, seed):
    A, n, A_glob, best = fit_table(S, groups, train_mask, n_groups)
    gate, cv_gain = cross_validated_gate(
        S, groups, np.flatnonzero(train_mask), n_groups, seed
    )

    return {
        "A": A,
        "A_gated": np.where(gate[:, None], A, A_glob),
        "A_glob": A_glob,
        "n": n,
        "best": best,
        "gate": gate,
        "cv_gain": cv_gain,
    }


def route(router, groups, probs, soft, gated):
    """Her sorgu icin secilen modelin indeksi."""
    table = router["A_gated"] if gated else router["A"]

    # Fikir 2: olasiliklarla agirlikli beklenen dogruluk; aksi halde tek tur.
    values = probs @ table if soft else table[groups]

    return choose(values, router["best"])
