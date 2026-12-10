# Security policy

## Reporting

If you find a security or privacy problem in this repository — for example a credential, a personal data item or
third-party content that should not have been published — please do **not** open a public issue. Use GitHub's
private vulnerability reporting ("Security" tab → "Report a vulnerability") or write to the corresponding author,
Yahya Baltacı (yahyabltc2@gmail.com). We will acknowledge the report and remove or rotate the affected material.

## What was checked before publication

See [`docs/REPRODUCIBILITY_AUDIT.md`](docs/REPRODUCIBILITY_AUDIT.md), section "Security and privacy audit":
Gitleaks on the working tree and the Git history, pattern searches for keys and tokens, masking of local paths and
cloud-account names in every copied file (including compressed logs), exclusion of billing exports, prompts, model
responses and embeddings. The GitHub Actions workflow re-runs Gitleaks on every push.

## Safe use

- `scripts/data/prepare_benchmark.py` downloads from a fixed HTTPS URL and refuses any archive whose SHA-256 differs
  from the pinned value; archive members are checked before extraction (no absolute paths, no `..`, regular files only).
- The released router (Mini Intelligence) loads `safetensors` weights and checks their SHA-256 against the values
  bundled with the package.
- The original experiment code loads its own `.pt` checkpoints with `torch.load`; only load checkpoint files you
  trust. No `.pt` file is published here.
- Level 3 cloud launchers (Modal) need your own credentials, which must never be committed. The repository's
  `.gitignore` excludes `.env` files and caches.
