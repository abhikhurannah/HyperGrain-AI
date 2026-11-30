Implementation and growth evidence

The PDF is output/pdf/HyperGrain_Implementation_and_Growth.pdf. Matched learning-curve runs compare original PLSR with the new accuracy-selected pipeline on identical subsets, seeds, inner-fold assignments and final test IDs. No synthetic rows enter that comparison. Baseline predictions are saved separately; new predictions/checkpoints are retained under outputs/robustness_v2.

Rebuild numerical evidence and figures with: .venv/bin/python scripts/build_growth_evidence.py
Build the PDF with a Python environment containing reportlab (requirements-report.txt), pandas and access to the project Matplotlib fonts: python scripts/create_implementation_growth_pdf.py

PDF verification is in pdf_verification.json. Growth figures and tables describe internal, previously exposed holdout evaluation, not independent external validation. All historical outputs and the original supplied report remain unchanged.
