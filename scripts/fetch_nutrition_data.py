"""Fetch exact public-source data and preserve the Tecator permission statement."""

from pathlib import Path
import hashlib, io, json, urllib.request, zipfile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "corn": (
        "https://eigenvector.com/wp-content/uploads/2019/06/corn.mat_.zip",
        "corn_verified.mat",
    ),
    "tecator": ("https://lib.stat.cmu.edu/datasets/tecator", "tecator.txt"),
}


def fetch():
    out = ROOT / "data/external_verified"
    out.mkdir(exist_ok=True)
    manifest = {}
    for key, (url, filename) in SOURCES.items():
        path = out / filename
        if not path.exists():
            raw = urllib.request.urlopen(
                urllib.request.Request(
                    url, headers={"User-Agent": "HyperGrain-research/1.0"}
                ),
                timeout=45,
            ).read()
            if key == "corn":
                archive = zipfile.ZipFile(io.BytesIO(raw))
                raw = archive.read(
                    next(n for n in archive.namelist() if n.lower().endswith(".mat"))
                )
            path.write_bytes(raw)
        manifest[key] = dict(
            url=url,
            file=str(path.relative_to(ROOT)),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            bytes=path.stat().st_size,
        )
    (out / "download_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    print(json.dumps(fetch(), indent=2))
