"""Create or verify the repository checkpoint inventory without loading pickles."""

from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models_manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoints():
    return sorted(
        p
        for p in (ROOT / "outputs").rglob("*")
        if p.is_file() and "checkpoints" in p.relative_to(ROOT).parts
    )


def write_manifest():
    files = checkpoints()
    document = {
        "schema_version": 1,
        "description": "Available experiment checkpoint files; final, nested, learning and pilot artifacts remain distinct.",
        "file_count": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
        "files": [
            dict(
                path=p.relative_to(ROOT).as_posix(),
                size_bytes=p.stat().st_size,
                sha256=sha256(p),
            )
            for p in files
        ],
    }
    MANIFEST.write_text(json.dumps(document, indent=2) + "\n")
    return document


def verify_manifest():
    document = json.loads(MANIFEST.read_text())
    expected = set()
    failures = []
    for record in document["files"]:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Manifest contains a non-repository path")
        if record["path"] in expected:
            raise ValueError("Duplicate manifest path")
        expected.add(record["path"])
        p = ROOT / relative
        if not p.is_file():
            failures.append(f"Missing: {relative}")
        elif p.stat().st_size != record["size_bytes"] or sha256(p) != record["sha256"]:
            failures.append(f"Checksum/size mismatch: {relative}")
    actual = {p.relative_to(ROOT).as_posix() for p in checkpoints()}
    failures.extend(f"Unlisted checkpoint: {p}" for p in sorted(actual - expected))
    if (
        len(expected) != document["file_count"]
        or sum(r["size_bytes"] for r in document["files"]) != document["total_bytes"]
    ):
        failures.append("Manifest totals do not match file records")
    if failures:
        print("\n".join(failures), file=sys.stderr)
        raise SystemExit(1)
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate inventory after intentionally changing checkpoint files",
    )
    args = parser.parse_args()
    document = write_manifest() if args.write else verify_manifest()
    print(
        f"{'Inventoried' if args.write else 'Verified'} {document['file_count']} checkpoint files ({document['total_bytes']/1e6:.1f} MB)"
    )
