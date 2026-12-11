# Applied Intelligence V2 CPU verification

The analyses in this release were designed after the original E01–E08 results. They are exploratory. The v1.0.0 experiment records, preregistration and robustness decisions document the original study.

## Verify the recorded results on a CPU

Clone the repository at the version associated with the manuscript and run from its root in a Python 3.12 environment:

~~~text
python -m pip install -r scripts/analysis/applied_intelligence_v2/requirements.txt
python -B -X utf8 scripts/analysis/applied_intelligence_v2/verify_cached.py --out v2-verified
python -B -X utf8 scripts/analysis/applied_intelligence_v2/plot.py --results v2-verified --out v2-figures
~~~

The verifier recomputes the results from stored predicted dataset labels, split records, candidate outcomes and test and validation probabilities. It compares split-level and aggregate tables, classifications and routing choices, both sets of paired intervals, reliability bins, transfer results and validation-only threshold selections against the archived output. It reads the exact original cache hashes from the D423 run records. The verifier uses no benchmark download, no model downloads and no fitting. Figures 4 and S1 regenerate from the output CSVs.

The five-split Dataset-Avg contrast (E07-A minus TF-IDF classifier plus lookup) is +0.81 percentage points, positive at the paired 95% interval level on 1/5 splits. The Sample-Avg contrast is +0.44 points, positive on 2/5 splits. The robustness criterion would require at least 3/5 splits. The ±1 pp reference for the five E08 contrasts is illustrative. The conditional intervals reflect shared query clusters across fixed runs, without a formal equivalence or non-inferiority claim.

## Reproduce the text-classifier predictions

The cached analysis independently checks reported classification and routing metrics given the stored classifier labels. Generating the labels, vocabulary size and solver-iteration diagnostics from scratch requires authorised access to the pinned benchmark's query text. Follow the [original Level 3 data setup](REPRODUCTION_GUIDE.md) and keep the prompt-bearing E07 export local.

~~~text
python -X utf8 scripts/data/verify_benchmark.py --keep v2-private-e07.json.xz
python -B -X utf8 scripts/analysis/applied_intelligence_v2/analyze.py --repo . --inputs v2-private-e07.json.xz --validation-cache data/applied_intelligence_v2/validation --out v2-from-benchmark
~~~

The second command fits only the lightweight TF-IDF and linear SVM classifier on the original fitting partitions using the fixed [configuration](../scripts/analysis/applied_intelligence_v2/config.json). It uses the recorded D423 probabilities and cached candidate correctness for each subsequent analysis.
