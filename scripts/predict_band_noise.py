"""Predict wheat composition from the new saved N/noise models."""

from pathlib import Path
import argparse, sys
import joblib, pandas as pd, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.nutrition import ROOT


def predict_file(task, input_csv, output_csv, N=500, seed=11):
    if (
        task not in ["wheat_protein", "wheat_moisture"]
        or N not in [150, 300, 500, 750]
        or seed not in [11, 22, 33]
    ):
        raise ValueError("Unsupported task, N or training seed")
    artifact = joblib.load(
        ROOT
        / f"outputs/band_noise_v2/checkpoints/{task}__final__After__N{N}__s{seed}.joblib"
    )
    frame = pd.read_csv(input_csv)
    cols = [str(w) for w in range(950, 1651, 5)]
    if not set(cols) <= set(frame):
        raise ValueError(
            "Expected the 141 original wavelength columns, 950 through 1650 nm in 5 nm steps"
        )
    X = frame[cols].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError("Input must contain finite measured spectra")
    result = pd.DataFrame(
        {
            "prediction": artifact["model"].predict(X),
            "target": task,
            "units": "original reported percentage scale",
            "nominal_training_N": N,
        }
    )
    if "ID" in frame:
        result.insert(0, "ID", frame.ID)
    result.to_csv(output_csv, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task", required=True, choices=["wheat_protein", "wheat_moisture"]
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    predict_file(args.task, args.input, args.output, args.n, args.seed)
