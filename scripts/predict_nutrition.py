"""Actual saved-model inference for one explicitly selected food/constituent task."""

from pathlib import Path
import sys, argparse
import joblib, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
TASKS = ["wheat_protein", "wheat_moisture", "corn_starch", "corn_oil", "tecator_fat"]


def predict_file(
    task, input_csv, output_csv, mode="ensemble", model_directory=None, instrument=None
):
    if task not in TASKS or mode not in ["ensemble", "baseline", "robust"]:
        raise ValueError("Unknown task or model mode")
    folder = (
        Path(model_directory)
        if model_directory
        else ROOT / "outputs/nutrition_v1/checkpoints"
    )
    artifact = (
        joblib.load(
            folder.parent
            / "robustness_mode/checkpoints"
            / f"{task}__robust_final.joblib"
        )
        if mode == "robust"
        else joblib.load(folder / f"{task}__final.joblib")
    )
    n = artifact["schema"]["n_bands"]
    frame = pd.read_csv(input_csv)
    # Channel names deliberately avoid implying precise Tecator channel wavelengths.
    expected = [f"band_{i:03d}" for i in range(n)]
    if not set(expected) <= set(frame):
        raise ValueError(
            f"Expected {n} ordered spectral channels named band_000 ... band_{n-1:03d}; use the matching dataset/instrument and source scale"
        )
    X = frame[expected].to_numpy(float)
    if not np.isfinite(X).all():
        raise ValueError("Spectra contain missing/nonfinite values")
    transfer_used = False
    if task.startswith("corn_"):
        instrument = instrument or "m5spec"
        if instrument not in ["m5spec", "mp5spec", "mp6spec"]:
            raise ValueError("Unknown corn instrument")
        if instrument != "m5spec":
            transfer = joblib.load(folder / f"corn_transfer_{instrument}.joblib")[
                "calibrator"
            ]
            X = transfer.transform(X)
            transfer_used = True
    elif instrument is not None:
        raise ValueError("Instrument transfer is only defined for the corn benchmark")
    model = (
        artifact["model"]
        if mode == "robust"
        else artifact["after"] if mode == "ensemble" else artifact["before"]
    )
    p = model.predict(X).ravel()
    result = pd.DataFrame(
        {
            "sample_id": (
                frame["sample_id"].astype(str)
                if "sample_id" in frame
                else frame.index.astype(str)
            ),
            "task": task,
            "model": mode,
            "prediction_source_units": p,
            "instrument": instrument or "dataset source",
            "paired_transfer_applied": transfer_used,
        }
    )
    result.to_csv(output_csv, index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--mode", default="ensemble", choices=["ensemble", "baseline", "robust"]
    )
    parser.add_argument(
        "--instrument",
        choices=["m5spec", "mp5spec", "mp6spec"],
        help="Corn only; secondary devices require the fitted paired calibrator",
    )
    args = parser.parse_args()
    predict_file(
        args.task, args.input, args.output, args.mode, instrument=args.instrument
    )
