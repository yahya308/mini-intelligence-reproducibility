import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

ROOT = REPO_ROOT / "data" / "llmrouterbench" / "bench"

dataset = ROOT / "math500"

json_files = list(dataset.rglob("*.json"))

print("Bulunan JSON sayisi:", len(json_files))

if not json_files:
    raise RuntimeError("JSON dosyasi bulunamadi.")

file = json_files[0]

print("\nDosya:")
print(file)

with open(file, "r", encoding="utf-8") as f:
    data = json.load(f)

print("\nModel genel performansi:", data.get("performance"))
print("Kayit sayisi:", data.get("counts"))

records = data.get("records", [])

if not records:
    raise RuntimeError("records bos.")

r = records[0]

print("\n" + "=" * 70)
print("ILK KAYIT")
print("=" * 70)

print("\nIndex:")
print(r.get("index"))

print("\nSorgu:")
print(r.get("origin_query"))

print("\nModel cevabi:")
print(r.get("prediction"))

print("\nGround truth:")
print(r.get("ground_truth"))

print("\nScore:")
print(r.get("score"))

print("\nPrompt tokens:")
print(r.get("prompt_tokens"))

print("\nCompletion tokens:")
print(r.get("completion_tokens"))

print("\nCost:")
print(r.get("cost"))