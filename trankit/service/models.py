# Added for this fork of Trankit (https://github.com/nlp-uoregon/trankit), Apache License 2.0.
"""Fetch released ALSI Trankit models by name (e.g. ``--model alsi-fr``).

The registry (model_registry.json, written by scripts/package_model.py) gives each model's release URL,
sha256, encoder and category. ``resolve`` downloads the zip once into the model cache, verifies the
checksum, unpacks it, makes sure the encoder is in the Hugging Face cache, and returns
(model_dir, embedding, category) for the backend.

Cache: $TRANKIT_MODEL_HOME or ~/.cache/trankit-alsi.   Manual: python -m trankit.service.models fetch alsi-fr
"""
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

REGISTRY_FILE = Path(os.environ.get("TRANKIT_MODEL_REGISTRY") or Path(__file__).with_name("model_registry.json"))


def registry():
    with REGISTRY_FILE.open(encoding="utf-8") as fh:
        return json.load(fh)


def cache_root():
    return Path(os.environ.get("TRANKIT_MODEL_HOME") or Path.home() / ".cache" / "trankit-alsi")


def _spec(name):
    reg = registry()
    if name not in reg:
        raise SystemExit(f"unknown model {name!r}; known: {', '.join(sorted(reg))}")
    return reg[name]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url, dest):
    print(f"Downloading {url}", file=sys.stderr, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "trankit-alsi-model-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as out:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def _safe_extract(zip_path, dest):
    dest = Path(dest).resolve()
    with zipfile.ZipFile(zip_path) as z:
        for m in z.namelist():
            target = (dest / m).resolve()
            if dest != target and dest not in target.parents:
                raise RuntimeError(f"unsafe path in model zip: {m}")
        z.extractall(dest)


def _encoder_cached(repo, files):
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, allow_patterns=files, local_files_only=True)
        return True
    except Exception:
        return False


def ensure_encoder(repo, files):
    """Make sure the encoder is in the HF cache. The CLI forces HF_HUB_OFFLINE=1, so download in a subprocess."""
    if not (os.path.isdir(repo) or _encoder_cached(repo, files)):
        print(f"Downloading encoder {repo} from Hugging Face (one time)", file=sys.stderr, flush=True)
        code = ("import sys; from huggingface_hub import snapshot_download; "
                "snapshot_download(sys.argv[1], allow_patterns=sys.argv[2:])")
        env = dict(os.environ, HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
        subprocess.run([sys.executable, "-c", code, repo, *files], check=True, env=env)


def fetch(name, force=False):
    """Download + verify + unpack model ``name``; return its model dir (holding <embedding key>/<category>/)."""
    spec = _spec(name)
    target = cache_root() / name / f"v{spec['version']}"
    marker = target / ".complete"
    if marker.exists() and not force:
        return target
    if not spec.get("sha256"):
        raise SystemExit(f"model {name!r} has no checksum in the registry (not released yet?); refusing to download")
    target.mkdir(parents=True, exist_ok=True)
    zip_path = target / "model.zip"
    _download(spec["url"], zip_path)
    got = _sha256(zip_path)
    if got != spec["sha256"]:
        zip_path.unlink()
        raise SystemExit(f"checksum mismatch for {name}: expected {spec['sha256']}, got {got}")
    _safe_extract(zip_path, target)
    zip_path.unlink()
    marker.write_text(spec["sha256"] + "\n")
    return target


def resolve(name):
    """Return (model_dir, embedding, category) for a registry name, fetching what is missing."""
    spec = _spec(name)
    model_dir = fetch(name)
    ensure_encoder(spec["embedding"], spec.get("encoder_files", ["*.json", "*.model", "*.safetensors"]))
    return str(model_dir), spec["embedding"], spec["category"]


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    if len(a) >= 1 and a[0] == "list":
        for k, v in registry().items():
            print(f"{k}\tv{v['version']}\t{v['embedding']}\t{v['description']}")
    elif len(a) >= 2 and a[0] == "fetch":
        d, emb, cat = resolve(a[1])
        print(f"{d}\t{emb}\t{cat}")
    else:
        raise SystemExit("usage: python -m trankit.service.models list | fetch NAME")


if __name__ == "__main__":
    main()
