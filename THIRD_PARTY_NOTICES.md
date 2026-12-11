# Third-party notices

This repository does not vendor third-party code or data except as listed in section 1. Everything else is referenced
(Git submodule, download script, model hub link) and remains under its own license.

## 1. Material included in this repository

### 1.1 Lines from LLMRouterBench (EmbedLLM evaluator)

`thesis/experiments/08_baseline_routers/embedllm_fast.py` reproduces lines 185–263 of
`baselines/EmbedLLM/algorithm/mf.py` of LLMRouterBench (commit `c77cb0506949d8f959e97967d2fefca0e8ff1b05`) verbatim
inside an exact, faster re-implementation of the evaluator loop. Derived records:
`thesis/experiments/01_strict_zero_shot/artifacts/per_query.csv.gz` and the per-query correctness values in the
`artifacts/` folders are derived from the cached outcomes of the LLMRouterBench data release. The V2
`data/applied_intelligence_v2/verification_inputs.json.xz` cache likewise includes binary candidate
correctness derived from that release. These benchmark-derived outcomes are covered by:

```text
MIT License

Copyright (c) 2025-2026 LLMRouterBench contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Scope: This license applies to the original code and benchmark data
contributions of LLMRouterBench, to the extent of the contributors' rights.
Third-party datasets, code, and other incorporated materials retain their
original licenses.
```

Source of the text: https://github.com/ynulihao/LLMRouterBench/blob/811df08b1b37646064eeb8cb6acfd498bf99885a/LICENSE
(added upstream on 2 Nov 2026; the same license is attached to the Hugging Face data release `NPULH/LLMRouterBench`
since revision `b95870f9`). The commit pinned as submodule (`c77cb05`) predates the license file.

### 1.2 Model and dataset names

Names of candidate models, datasets and published routers appear in records and documentation for identification
only. No dataset item, prompt, reference answer or model response is included.

## 2. Material referenced, not included

| Component | Use | License | How obtained |
|---|---|---|---|
| LLMRouterBench code (incl. adaptors and baselines AvengersPro, EmbedLLM, GraphRouter (MIT, © 2024 U Lab @ UIUC), Best-route-llm (MIT, © Microsoft), RouterDC, MODEL-SAT) | data loading, official split, baseline code | MIT (scope clause above); some baselines carry their own MIT notices | Git submodule `external/LLMRouterBench` at `c77cb05` |
| LLMRouterBench data release | cached candidate outcomes and prompts | MIT for the contributors' material; each underlying dataset (AIME, MATH-500, MathBench, MBPP, HumanEval, LiveCodeBench, KOR-Bench, Knights and Knaves, BBH, MMLU-Pro, GPQA, FinQA, MedQA, EmoryNLP, MELD, ARC-Challenge) keeps its own license and terms | `scripts/data/prepare_benchmark.py` |
| Laya (model and package) | starting checkpoint, tokenizer, E01–E05 option scoring | Apache-2.0 | Hugging Face `convaiinnovations/laya`; GitHub `NandhaKishorM/laya` @ `d1282e79` |
| ModernBERT-large | encoder architecture inside Laya | Apache-2.0 | via Laya |
| gte-Qwen2-7B-instruct | frozen embeddings for E08 | Apache-2.0 | Hugging Face `Alibaba-NLP/gte-Qwen2-7B-instruct` @ `a8d08b3` |
| Mini Intelligence v1.0.0 / v2.0.0 | released routers (Level 2) | Apache-2.0 (includes a NOTICE for Laya) | GitHub `yahya308/Mini-Intelligence`; Hugging Face `Yahya308/Mini-Intelligence` |
| Python packages (numpy, pandas, matplotlib, PyYAML, PyTorch, transformers, scikit-learn, …) | runtime | their own licenses | `pip` |

Using this repository does not grant any right to the third-party material beyond its own license. Users who
download the benchmark are responsible for complying with the terms of the underlying datasets.
