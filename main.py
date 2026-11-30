"""Reproducible scientific entry point. Historical entry point is archived in docs/."""

from src.scientific_pipeline import run
import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/sample_scaling.yaml")
    run(parser.parse_args().config)
