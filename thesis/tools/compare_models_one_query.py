import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

ROOT = REPO_ROOT / "data" / "llmrouterbench" / "bench"
DATASET = "math500"
SPLIT = "test"

dataset_dir = ROOT / DATASET / SPLIT

json_files = list(dataset_dir.rglob("*.json"))

print(f"Bulunan model dosyasi: {len(json_files)}")

if not json_files:
    raise RuntimeError("Model dosyasi bulunamadi.")

# İlk dosyadan referans soru al
with open(json_files[0], "r", encoding="utf-8") as f:
    first_data = json.load(f)

records = first_data["records"]

# İstersen burayı değiştir:
QUERY_INDEX = 0

reference_record = records[QUERY_INDEX]

query_text = reference_record["origin_query"]
ground_truth = reference_record["ground_truth"]
record_index = reference_record["index"]

print()
print("=" * 100)
print("SORGU")
print("=" * 100)

print(query_text)

print()
print("GROUND TRUTH:")
print(ground_truth)

print()
print("=" * 100)
print("MODEL SONUCLARI")
print("=" * 100)

results = []

for file in json_files:

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    model_name = file.parent.name

    model_records = data.get("records", [])

    # Aynı index'teki soruyu bul
    record = None

    for r in model_records:
        if r.get("index") == record_index:
            record = r
            break

    if record is None:
        continue

    results.append({
        "model": model_name,
        "score": record.get("score"),
        "prediction": record.get("prediction"),
        "prompt_tokens": record.get("prompt_tokens"),
        "completion_tokens": record.get("completion_tokens"),
        "cost": record.get("cost"),
        "overall_performance": data.get("performance")
    })

# Önce doğru çözenler
results.sort(
    key=lambda x: (
        -(x["score"] if x["score"] is not None else -1),
        -(x["overall_performance"] if x["overall_performance"] is not None else 0)
    )
)

correct_count = 0

for i, result in enumerate(results, start=1):

    score = result["score"]

    if score == 1 or score == 1.0:
        status = "DOGRU"
        correct_count += 1
    else:
        status = "YANLIS"

    print()
    print(f"[{i}] {result['model']}")
    print(f"Durum              : {status}")
    print(f"Score              : {score}")
    print(f"Genel Math500 perf.: {result['overall_performance']}")
    print(f"Prompt tokens      : {result['prompt_tokens']}")
    print(f"Completion tokens  : {result['completion_tokens']}")
    print(f"Cost               : {result['cost']}")

    prediction = str(result["prediction"])

    # Çok uzun cevabı terminale basma
    if len(prediction) > 300:
        prediction = prediction[:300] + "..."

    print(f"Cevap              : {prediction}")

print()
print("=" * 100)
print("OZET")
print("=" * 100)

print("Toplam model :", len(results))
print("Dogru model  :", correct_count)
print("Yanlis model :", len(results) - correct_count)

if results:
    print(
        "Dogru cevap oranı:",
        f"{correct_count / len(results):.2%}"
    )