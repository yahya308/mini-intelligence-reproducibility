"""Route your own queries with the released E07-A checkpoint (Mini Intelligence v2.0.0).

IMPORTANT: the public checkpoint is the E07-A model of the ARC-Challenge transfer run (fitted and validated on the 15
LLMRouterBench datasets). It is not the model of any official split and not the LiveCodeBench transfer model; see
docs/MODEL_AVAILABILITY.md. The candidate pool is the paper's fixed set of 20 open 7-9B models.

Requirements (Level 2): pip install -r requirements-inference.txt
The first call downloads 1.6 GB from https://huggingface.co/Yahya308/Mini-Intelligence at the pinned revision
89aab85dd0a906c2c42399237786451fffc2afdb; every file is checked against the SHA-256 bundled with the package.

Usage:
    python scripts/inference/route_queries.py "Write a Python function that reverses a linked list."
    python scripts/inference/route_queries.py --file queries.txt [--device cpu|cuda] [--policy raw|gated] [--top 3]
    python scripts/inference/route_queries.py --model-dir PATH ...   # use a local copy of the Hugging Face files
"""

from __future__ import annotations

import argparse
import json
import sys


def load_router(device, model_dir):
    try:
        from mini_intelligence import MiniIntelligence
    except ImportError as exc:
        raise SystemExit("mini_intelligence is not installed. Level 2 needs: pip install -r requirements-inference.txt"
                         f" ({exc})") from exc
    import mini_intelligence.router as mir
    if mir.HF_REVISION != "89aab85dd0a906c2c42399237786451fffc2afdb":
        raise SystemExit(f"unexpected Mini Intelligence build (pinned revision {mir.HF_REVISION}); install v2.0.0")
    return MiniIntelligence(device=device, model_dir=model_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="*", help="query text(s)")
    ap.add_argument("--file", help="text file with one query per line")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if available)")
    ap.add_argument("--policy", default="raw", choices=["raw", "gated"],
                    help="raw = highest predicted success (paper's primary rule); gated = Best-Single fallback")
    ap.add_argument("--top", type=int, default=3, help="number of candidates to print")
    ap.add_argument("--model-dir", help="local folder with the Hugging Face files (checked against the SHA-256)")
    ap.add_argument("--json", action="store_true", help="print JSON lines")
    args = ap.parse_args()
    queries = list(args.query)
    if args.file:
        with open(args.file, encoding="utf-8") as fh:
            queries += [line.rstrip("\n") for line in fh if line.strip()]
    if not queries:
        ap.error("give at least one query or --file")
    router = load_router(args.device, args.model_dir)
    for q, d in zip(queries, router.predict_batch(queries, policy=args.policy)):
        top = sorted(d["probabilities"].items(), key=lambda kv: -kv[1])[: args.top]
        if args.json:
            print(json.dumps({"query": q, "selected_model": d["selected_model"], "used_fallback": d["used_fallback"],
                              "top": top}, ensure_ascii=False))
        else:
            print(f"\n{q[:100]}{'...' if len(q) > 100 else ''}\n  -> {d['selected_model']}"
                  + (" (fallback)" if d["used_fallback"] else ""))
            for name, p in top:
                print(f"     {p:6.3f}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
