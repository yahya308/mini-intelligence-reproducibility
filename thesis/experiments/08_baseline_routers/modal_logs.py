"""Compress the bulky run logs of one launch on the e08-runs volume (CPU only, seconds, < 0.01 $), so that fetching
them over a mobile connection stays small. The GraphRouter logs repeat two PyTorch warnings every epoch (6.7 MB each);
xz keeps them complete. ``modal_launch.py fetch`` then takes ``logs_xz/<name>.log.xz`` instead of ``logs/<name>.log``.

    modal run <E08>/modal_logs.py --tag real_136d2d8
"""

import modal

app = modal.App("e08-logs")
runs_vol = modal.Volume.from_name("e08-runs", version=2)


@app.function(image=modal.Image.debian_slim(python_version="3.12"), cpu=0.25, memory=1024, timeout=900,
              volumes={"/runs": runs_vol})
def compress(tag: str, min_mb: float = 1.0):
    import hashlib
    import lzma
    from pathlib import Path

    src, dst = Path("/runs/out", tag, "logs"), Path("/runs/out", tag, "logs_xz")
    dst.mkdir(parents=True, exist_ok=True)
    done = {}
    for path in sorted(src.glob("*.log")):
        data = path.read_bytes()
        if len(data) < min_mb * 1e6:
            continue
        packed = lzma.compress(data, preset=9)
        assert lzma.decompress(packed) == data
        (dst / f"{path.name}.xz").write_bytes(packed)
        done[path.name] = dict(bytes=len(data), xz_bytes=len(packed), sha256=hashlib.sha256(data).hexdigest())
    runs_vol.commit()
    return done


@app.local_entrypoint()
def main(tag: str, min_mb: float = 1.0):
    import json

    print(json.dumps(compress.remote(tag, min_mb), indent=1))
