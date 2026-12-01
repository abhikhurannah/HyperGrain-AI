"""Package the trained band-selection extension over the existing checkout."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
files = []
for directory in ['src', 'configs', 'scripts', 'tests', 'outputs/band_noise_v2']:
    files.extend(p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
for name in ['README.md','app.py','index.html','requirements.txt','requirements-lock.txt','outputs/band_noise_tests.txt','outputs/corrected/split.json','output/pdf/HyperGrain_Band_Selection_Noise_Report.pdf']:
    files.append(ROOT/name)
files = sorted(set(files))
out = ROOT/'deliverables/HyperGrain_band_selection_noise.zip'
out.parent.mkdir(exist_ok=True)
manifest = {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
with ZipFile(out,'w',ZIP_DEFLATED,compresslevel=6) as archive:
    for p in files:
        archive.write(p,p.relative_to(ROOT))
    archive.writestr('sha256_manifest.json',json.dumps(manifest,indent=2))
    archive.writestr('BAND_NOISE_DELIVERY.txt','Extract over the existing HyperGrain checkout. Includes 108 fitted artifacts and all final v2 predictions, metrics, provenance, audits, wavelength selections and report. Existing wheat source data and older nutrition/dashboard outputs are inherited from the existing project. Read README.md for exact commands and limitations. Nominal N includes augmented training copies; measured N stays 150. Only load trusted joblib model files.\n')
with ZipFile(out) as archive:
    assert archive.testzip() is None
print(f'{len(files)} files; {out.stat().st_size/1e6:.1f} MB; {out}')
