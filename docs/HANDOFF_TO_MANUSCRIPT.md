# Handoff note for the manuscript revision

Short note for whoever edits the Applied Intelligence manuscript (LaTeX sources in the authors' workspace; this
repository did not modify them).

1. **Repository is public**: https://github.com/yahya308/mini-intelligence-reproducibility — release `v1.0.0`
   (https://github.com/yahya308/mini-intelligence-reproducibility/releases/tag/v1.0.0, commit
   `dc0bc160fb4820433b15b236219894c4c9584ffd`). Replace `[REPRODUCIBILITY_REPOSITORY_URL]` and the
   "planned release" sentences with the text in [`PAPER_AVAILABILITY_STATEMENT.md`](PAPER_AVAILABILITY_STATEMENT.md)
   (Code and model availability, Data availability, two sentences in Limitations and Implementation).
2. **All numbers verified, no correction needed.** All 183 `\res{}` numbers of the 2026-12-10 draft were recomputed
   from the recorded outputs (179 on CPU, 4 with the benchmark data); every cell of the main, transfer and
   replication tables, the preregistered-contrast table, the figure data, Online Resource 1 (per-dataset and transfer
   tables) and Online Resource 2 (499 cells) agrees. If numbers change in a later revision, re-export
   `configs/paper_reference_values.yaml` and run `python scripts/verify_results.py`.
3. **Optional precision** (Discussion/Limitations): "two fair-arm selections lie on grid boundaries (Avengers and
   gte-kNN)" — EmbedLLM's selection is also at the upper end of its 2 × 2 grid, which has no interior point; e.g.
   "Avengers and gte-kNN selected the largest neighbourhood size of their grids (EmbedLLM's 2 × 2 grid has no interior
   point)".
4. **Cosmetic**: Online Resource 2 `dataset_and_transfer.csv` prints `-0.00` for MATH-500 (E07-A) and EmoryNLP
   (Dataset Oracle); the values are exactly zero.
5. **DOI**: the Springer Nature code policy recommends a persistent identifier (a GitHub link alone is "not
   sufficient"). If the authors archive the release on Zenodo, cite the DOI in the references and the statement.
6. **Unchanged facts to keep consistent**: the public checkpoint is the ARC-Challenge E07-A model (not an
   official-split model); RouterDC and MODEL-SAT were not re-run; E07-A is not robustly better than Avengers or
   EmbedLLM; LiveCodeBench transfer: E07-A 27.87% vs Best Single 67.68%.
