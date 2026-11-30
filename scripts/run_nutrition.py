from pathlib import Path
import sys, argparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import run

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/nutrition.yaml")
    run(p.parse_args().config)
