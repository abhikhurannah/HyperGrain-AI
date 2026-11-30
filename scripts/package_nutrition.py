"""Package the executed nutrition extension over an existing project checkout."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
files = []
for directory in ['src', 'configs', 'scripts', 'tests', 'outputs/nutrition_v1']:
    files.extend(p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for name in ['README.md', 'app.py', 'index.html', 'requirements.txt', 'requirements-lock.txt', 'outputs/nutrition_tests.txt', 'outputs/corrected/split.json', 'data/external_verified/tecator.txt', 'data/external_verified/download_manifest.json', 'output/pdf/HyperGrain_Nutrition_Extension_Report.pdf']:
    files.append(ROOT / name)
files = sorted(set(files))
manifest = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
out = ROOT / 'deliverables/HyperGrain_nutrition_extension.zip'
out.parent.mkdir(exist_ok=True)
with ZipFile(out, 'w', ZIP_DEFLATED, compresslevel=6) as archive:
    for p in files:
        archive.write(p, p.relative_to(ROOT))
    archive.writestr('sha256_manifest.json', json.dumps(manifest, indent=2))
    archive.writestr('NUTRITION_DELIVERY.txt', 'Extract over the existing HyperGrain checkout. Includes 102 fitted artifacts, raw predictions, audits and report. Existing wheat source data and prior experiment outputs are not duplicated. Download corn with .venv/bin/python scripts/fetch_nutrition_data.py. Tecator original permission text is retained. See README.md and the PDF for reproduction and limitations. Only load trusted joblib model files.\n')
with ZipFile(out) as archive:
    assert archive.testzip() is None
print(f'{len(files)} files; {out.stat().st_size / 1e6:.1f} MB; {out}')
