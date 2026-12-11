#!/usr/bin/env python3
# Added for this fork of Trankit (https://github.com/nlp-uoregon/trankit), Apache License 2.0.
"""Package a trained model for a GitHub release and update the registry checksum.

  python3 scripts/package_model.py models/camembert_fr --license /path/to/ALSI/LICENSE.md --out dist/

Creates dist/trankit_fr_v2_camembert.zip holding <embedding key>/<category>/ (only the files the pipeline needs),
model.json, MODEL_CARD.md and LICENSE.md; writes its sha256 into trankit/service/model_registry.json; prints the upload command.
It does NOT upload anything.
"""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
REG = HERE / "trankit" / "service" / "model_registry.json"
NEEDED = ("customized-mwt.tokenizer.mdl", "customized-mwt.tagger.mdl", "customized-mwt.vocabs.json",
          "customized-mwt_mwt_expander.pt", "customized-mwt_lemmatizer.pt", "customized-mwt.downloaded")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--license", type=Path, required=True, help="ALSI model license file")
    ap.add_argument("--name", default="alsi-fr")
    ap.add_argument("--out", type=Path, default=HERE / "dist")
    a = ap.parse_args()
    if not a.license.is_file():
        ap.error(f"license file not found: {a.license}")
    reg = json.loads(REG.read_text(encoding="utf-8"))
    spec = reg[a.name]
    key = spec["embedding"].replace("/", "--")
    src = a.model_dir / key / spec["category"]
    missing = [f for f in NEEDED if not (src / f).exists()]
    if missing:
        raise SystemExit(f"missing in {src}: {missing}")
    asset = Path(spec["url"]).name
    a.out.mkdir(parents=True, exist_ok=True)
    zpath = a.out / asset
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in NEEDED:
            z.write(src / f, f"{key}/{spec['category']}/{f}")
        z.writestr("model.json", json.dumps({k: spec[k] for k in ("version", "embedding", "category")}, indent=2))
        z.write(HERE / "release" / "MODEL_CARD.md", "MODEL_CARD.md")
        z.write(a.license, "LICENSE.md")
    h = hashlib.sha256(zpath.read_bytes()).hexdigest()
    spec["sha256"] = h
    REG.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    tag = spec["url"].split("/download/")[1].split("/")[0]
    print(f"{zpath}  {zpath.stat().st_size / 1e6:.1f} MB  sha256 {h}")
    print(f"registry updated: {REG}")
    print(f"upload (not run):  gh release upload {tag} {zpath} -R gloignon/ALSI")
    print("then commit the registry change and push the fork so ALSI can install it")


if __name__ == "__main__":
    main()
