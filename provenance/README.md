# Provenance of the published experiment records

`thesis/` is a file-level snapshot of the authors' private development repository (GitHub, private) at commit
`6cc212a588c0f55cb19f88a275236bb4bb855744` (5 Dec 2026, the last commit of the study). It was built by
[`../tools/build_snapshot.py`](../tools/build_snapshot.py) from committed Git blobs (not from a working tree). The
private Git history was not transferred.

| File | Content |
|---|---|
| [`snapshot_manifest.csv`](snapshot_manifest.csv) | one row per published file: release path, source path, source commit, Git blob id, SHA-256 and size of the original and of the published bytes, transform, redaction counts |
| [`excluded_files.csv`](excluded_files.csv) | the 27 tracked files under `thesis/` that were not published, with SHA-256 and the reason |
| [`cloud_cost_summary.json`](cloud_cost_summary.json) | totals of the raw cloud billing exports (not published) per experiment, app and resource |

## Transforms

| Transform | Files | Meaning |
|---|---:|---|
| `verbatim` | 458 | bytes identical to the original |
| `redacted` | 91 | local paths / cloud-account names masked; nothing else changed |
| `gzip` | 9 | text file > 1 MB stored as `<name>.gz` (level 9, mtime 0); decompression gives the original bytes (`scripts/setup/restore_compressed.py` checks this) |
| `redacted+gzip` | 9 | an originally gzip-compressed log, or a large text file, with masked paths |

## Redaction rules (applied to text only, in this order)

| Rule | Pattern (case-insensitive; `\`, `\\` or `/` as separator) | Replacement |
|---|---|---|
| local-workspace | `C:\Users\<user>\Desktop\<workspace folder>` | `<LOCAL_WORKSPACE>` |
| local-appdata | `C:\Users\<user>\AppData\Local` | `<LOCAL_APPDATA>` |
| local-home | `C:\Users\<user>` and `/c/Users/<user>` | `<HOME>` |
| modal-workspace-url | `modal.com/apps/<workspace>/` | `modal.com/apps/<modal-workspace>/` |
| modal-profile | ``profil `<workspace>` `` in cloud instructions | ``profil `<modal-profile>` `` |

The private repository path `<LOCAL_WORKSPACE>\adaptive-llm-routing` therefore corresponds to the root of this
repository. GitHub user names in public URLs (e.g. the Mini Intelligence repository) were kept. Modal app ids were
kept (they give no access without the account's credentials) because cost records refer to them.

Because only the masked copies are published, the SHA-256 of a redacted file differs from the hash recorded for the
original; both hashes are in the manifest, so the authors can demonstrate equality with the private originals on
request.

## Excluded material

The exclusion list contains: a feasibility study for a local demonstration dashboard and an early design note (not
part of the study), the pre-study MATH-500 exploration and its builder script (not reported), a Word export of a
published Markdown report (duplicate), 14 E06 checkpoint files (pickle format; available on request), and nine raw
cloud billing exports (account data; aggregated here).
