# Reproducibility guide

Run commands from the repository root. The execution tested here used the local .venv; exact dependencies are in requirements-lock.txt. No global packages or source labels need changing.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
MPLCONFIGDIR=/tmp/hypergrain-mpl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python main.py --config configs/sample_scaling.yaml
.venv/bin/python scripts/finalize_research.py
MPLCONFIGDIR=/tmp/hypergrain-mpl .venv/bin/python -m pytest -q
.venv/bin/python app.py
```

Open http://localhost:8501. The dashboard explicitly shows pending results until the full run writes dashboard.json. It never substitutes historical or simulated predictions.

Completed runs are immutable: change `output` in a copied configuration (for example outputs/replication_01) before a fresh scientific run. The standard dashboard and finalization script currently read outputs/corrected; point those consumers to the chosen directory when inspecting a separate replication. A partial run in the same output directory automatically recovers completed checkpoint/metric pairs; deterministic predictions and provenance are reconstructed from saved models and seeds. Partial provenance is regenerated only from fitting parents. Interrupted initial and resumed logs remain in outputs/.

Four independent local worker processes execute model fits. Seeded randomness is local to each process; deterministic torch algorithms and one-thread fitting avoid concurrency dependence. Order-preserving collection yields stable CSV order. Resume requires the same configuration and source data. Do not change split, preprocessing, architecture, augmentation, seeds or model settings in a partial output directory. Finalized run input/config and checkpoint hashes can be retained for auditing. Cross-version or cross-hardware floating-point equality is not guaranteed.

The published protocol uses ten seeds, four nested real subset sizes, two targets, four models, one no-augmentation baseline and eight exploratory augmentation methods at three ratios: 2,320 final fitted model evaluations, excluding inner tuning fits. A smaller smoke run must use a separate output directory and be labelled a smoke test. Unit tests use real training subsets; synthetic perturbations are tested only as derived training observations, not as invented scientific reference samples.

Checkpoint files use joblib and, for CNN, contain state_dict, fitted spectral/column transforms, target scaling, fit/validation parent IDs and architecture description. Classical checkpoints contain the complete fitted sklearn pipeline. Only load trusted local checkpoints. CNN histories are in the checkpoints directory. All raw holdout predictions, targets, residuals, seeds and run IDs are exported. Provenance includes every generated observation used in final fitting; inner CV provenance is reproducibly regenerated from fold seeds and original training IDs rather than exported per grid candidate.

Publication figures live under outputs/publication_figures at 300 DPI. Historical results remain untouched under their original paths and are copied under outputs/historical. The supplied PDF is unchanged; revised report sections are in docs/revised_thesis_sections.md. This work does not certify the data's source laboratory methods, prove biological independence, validate spatial chemistry, or provide independent external validation.

## Supplementary validation

After the primary split exists, run `.venv/bin/python scripts/nested_validation.py` for the training-only 3×3 nested-CV diagnostic. Run `.venv/bin/python main.py --config configs/wavelength_shift.yaml` for the separate tolerance-bounded wavelength-shift sensitivity supplement (ten seeds, both targets, all four models, ratios 1/2/3). It writes outputs/wavelength_shift_supplement and does not replace the primary experiment. Only its no-augmentation reference and augmentation comparisons are populated; its genuine-learning-curve CSVs are intentionally empty. Wavelength-shift amplitudes are uniformly sampled within ±0.05 nm, based on the metadata accuracy tolerance, with linear interpolation and constant endpoint extension. This is an exploratory tolerance scenario, not a measured wavelength-error distribution.
