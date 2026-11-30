"""Package the new improvement study as an add-on to the preserved corrected checkout."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]
files = []
for directory in ["src", "configs", "scripts", "tests", "outputs/robustness_v2"]:
    files.extend(
        p
        for p in (ROOT / directory).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
files.extend(
    ROOT / name
    for name in [
        "README.md",
        "main.py",
        "app.py",
        "index.html",
        "requirements.txt",
        "requirements-lock.txt",
        "LICENSE",
        "docs/robustness_improvement_report.md",
        "docs/sample_scaling_methodology.md",
        "docs/sample_scaling_limitations.md",
        "docs/implementation_change_log.md",
        "outputs/robustness_tests.txt",
        "outputs/corrected/split.json",
        "data/sensAIfood_Perten/Wheat_sensAIfood_Perten.csv",
        "data/sensAIfood_Perten/Wheat_sensAIfood_Perten_metadata.xlsx",
    ]
)
manifest = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(set(files))
}
out = ROOT / "deliverables/HyperGrain_robustness_improvement.zip"
out.parent.mkdir(exist_ok=True)
with ZipFile(out, "w", ZIP_DEFLATED, compresslevel=6) as archive:
    for p in sorted(set(files)):
        archive.write(p, p.relative_to(ROOT))
    archive.writestr("sha256_manifest.json", json.dumps(manifest, indent=2))
    archive.writestr(
        "IMPROVEMENT_DELIVERY.md",
        "# Improvement add-on\n\nExtract over the existing corrected HyperGrain-AI checkout. This contains the new source, all new study outputs and all 424 new fitted models; earlier experiment outputs/checkpoints remain in the previous delivery and are not duplicated here. Read docs/robustness_improvement_report.md for methods, actual results, reproduction and limitations.\n",
    )
with ZipFile(out) as archive:
    assert archive.testzip() is None
print(f"{len(manifest)} files; {out.stat().st_size/1e6:.1f} MB")
