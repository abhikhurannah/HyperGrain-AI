"""Canonical import entry point keeps fitted checkpoint classes portable."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.robustness import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/robustness.yaml")
    run(parser.parse_args().config)
