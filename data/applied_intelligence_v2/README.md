# Prompt-free inputs for the V2 analyses

- `verification_inputs.json.xz` contains benchmark record keys, binary cached candidate correctness, candidate order, ordered split indices and numeric cluster IDs. Cluster IDs express equality of full prompts within a dataset and preserve the order needed for the recorded split-overlap bootstrap. They are numeric surrogates rather than prompt hashes.
- `classifier_labels.csv.gz` contains stored test-time classifier assignments by run and benchmark record key. `classifier_fit_diagnostics.csv` contains the two saved fitting diagnostics per run.
- `validation/*.npz` are the seven original D423 run files referenced by the existing E07 run JSONs. Each contains integer row indices and numeric success probabilities for validation and test records. The test scores also exist in the v1.0.0 test probability export.
- `SHA256.json` records the hashes of these files and the benchmark export from which the non-text fields were derived.

The database distinguishes study-generated predictions and results under CC BY 4.0 from cached binary candidate correctness derived from the LLMRouterBench release under its contributors' MIT notice. The original licenses remain in force for underlying datasets. The published inputs contain no raw benchmark question or answer text, model response text, embeddings, classifier vocabulary, model weights or credentials. See [NOTICE](../../NOTICE) and [third-party notices](../../THIRD_PARTY_NOTICES.md).
