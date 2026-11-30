"""Package source, research documentation and outputs without runtime or Git internals."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
out = ROOT / "deliverables"
out.mkdir(exist_ok=True)
files = []
for folder in ["src", "configs", "tests", "scripts", "docs", "outputs"]:
    files.extend(
        p
        for p in (ROOT / folder).rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.name != "report_extracted.txt"
    )
files.extend(
    ROOT / p
    for p in [
        "README.md",
        "main.py",
        "app.py",
        "index.html",
        "requirements.txt",
        "requirements-lock.txt",
        "LICENSE",
        ".gitignore",
    ]
)
files.extend(
    ROOT / "data/sensAIfood_Perten" / name
    for name in ["Wheat_sensAIfood_Perten.csv", "Wheat_sensAIfood_Perten_metadata.xlsx"]
)
manifest = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(set(files))
}
(out / "sha256_manifest.json").write_text(json.dumps(manifest, indent=2))
with ZipFile(
    out / "HyperGrain_scientific_validation.zip",
    "w",
    compression=ZIP_DEFLATED,
    compresslevel=6,
) as z:
    for p in sorted(set(files)):
        z.write(p, p.relative_to(ROOT))
    z.write(out / "sha256_manifest.json", "sha256_manifest.json")
with ZipFile(out / "HyperGrain_scientific_validation.zip") as z:
    assert z.testzip() is None
print(
    f'Packaged {len(manifest)} files, {(out/"HyperGrain_scientific_validation.zip").stat().st_size/1e6:.1f} MB'
)
