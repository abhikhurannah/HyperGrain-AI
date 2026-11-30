"""Predict real input spectra with a saved fitted accuracy or robustness pipeline."""

import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]


def predict_csv(input_path, output_path, mode):
    if mode not in ["accuracy", "robust"]:
        raise ValueError("Choose accuracy or robust mode")
    frame = pd.read_csv(input_path)
    bands = [str(n) for n in range(950, 1651, 5)]
    if not set(bands) <= set(frame):
        raise ValueError(
            "Input needs 141 spectral columns named 950, 955, ..., 1650 in the original measurement units"
        )
    X = frame[bands].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError("Spectra contain nonfinite values")
    result = pd.DataFrame(
        {
            "sample_id": (
                frame["ID"].astype(str) if "ID" in frame else frame.index.astype(str)
            ),
            "mode": mode,
        }
    )
    for target in ["protein", "moisture"]:
        filename = (
            f"comparison_{target}_AccuracySelected.joblib"
            if mode == "accuracy"
            else f"final_{target}.joblib"
        )
        artifact = joblib.load(ROOT / "outputs/robustness_v2/checkpoints" / filename)
        result[f"predicted_{target}_percent"] = artifact["model"].predict(X).ravel()
    result.to_csv(output_path, index=False)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--mode", required=True, choices=["accuracy", "robust"])
    args = p.parse_args()
    predict_csv(args.input, args.output, args.mode)
