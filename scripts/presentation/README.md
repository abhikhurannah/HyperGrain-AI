# Reproducing the revised PowerPoint

The original deck is preserved under `presentations/`. The revised copy adds two slides after the original sample-size results. All three new graphs are native editable charts and read their values from `outputs/band_noise_v2/before_after.csv`. Chart values round to six decimal places for portable embedded spreadsheets; the CSV retains full precision.

The scripts use the Codex bundled `@oai/artifact-tool` and presentation validation helpers. They are not Python model-training dependencies. From the repository root, set the environment variables below to your installed runtime locations:

```bash
export HYPERGRAIN_NODE_MODULES=/path/to/runtime/node_modules
export HYPERGRAIN_PRESENTATIONS_SKILL=/path/to/installed/presentations/skill
export HYPERGRAIN_REPORT_PYTHON=/path/to/report-capable/python3
/path/to/runtime/node scripts/presentation/build_improved.mjs
python3 scripts/presentation/restore_workbook.py
/path/to/runtime/node scripts/presentation/finalize.mjs
```

The finalizer refuses to overwrite a final file. Preserve the delivered deck and choose a fresh final filename when reproducing. Build/validation staging uses `.presentation-build/`, which Git ignores.

`restore_workbook.py` restores the **actual original embedded spreadsheet** and its relationship, which the importer/exporter otherwise drops. It refreshes one historical chart cache from the exact existing worksheet value (0.8310999999999999), preserving the displayed 0.8311 and the workbook bytes. It does not fabricate an original workbook or its formulas. The finalizer creates new embedded spreadsheets for the three added charts from their literal, cited result data.

The saved deck has 21 slides. Slides 15 and 16 show the new improvement and N-scaling results. The earlier slides retain the older SPXY results and historical project statements; the added slides and `improvement.md` label the updated 120/30 experiment separately.
