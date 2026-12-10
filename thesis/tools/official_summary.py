import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
LLMROUTERBENCH_ROOT = REPO_ROOT / "external" / "LLMRouterBench"

sys.path.insert(0, str(LLMROUTERBENCH_ROOT))

# LLMRouterBench JSON dosyalarini encoding belirtmeden aciyor. UTF-8 modu
# kapaliysa (Windows varsayilani cp1254) bazi dosyalar hata vermeden atlanir.
if not sys.flags.utf8_mode:
    raise RuntimeError(
        "UTF-8 modu kapali. 'python -X utf8 official_summary.py' ile ya da "
        "PYTHONUTF8=1 ortam degiskeniyle calistirin."
    )

from baselines import BaselineDataLoader, BaselineAggregator

CONFIG = REPO_ROOT / "thesis" / "config" / "llmrouterbench_performance.yaml"

# results_dir config'te repo kokune gore yazili; calisma dizininden
# bagimsiz olmasi icin mutlak yola ceviriyoruz.
with open(CONFIG, "r", encoding="utf-8-sig") as f:
    config = yaml.safe_load(f)["baseline"]

config["results_dir"] = str(REPO_ROOT / config["results_dir"])

loader = BaselineDataLoader(config=config)

records = loader.load_all_records()

print("Toplam kayit:", len(records))

agg = BaselineAggregator(
    records,
    data_loader=loader
)

agg.print_summary_tables(
    score_as_percent=True,
    test_mode=False
)
