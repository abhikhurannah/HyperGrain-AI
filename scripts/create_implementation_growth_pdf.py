"""Build a readable six-page implementation/growth report from executed CSVs."""

from pathlib import Path
import json
from xml.sax.saxutils import escape
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    PageBreak,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
OUT.mkdir(parents=True, exist_ok=True)
FONT = next(
    (ROOT / ".venv/lib").glob("python*/site-packages/matplotlib/mpl-data/fonts/ttf")
)
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuBold", str(FONT / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFontFamily(
    "DejaVu",
    normal="DejaVu",
    bold="DejaVuBold",
    italic="DejaVu",
    boldItalic="DejaVuBold",
)
NAVY = colors.HexColor("#173e61")
TEAL = colors.HexColor("#187b65")
LIGHT = colors.HexColor("#edf3f8")
INK = colors.HexColor("#173047")
styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        name="BodyCustom",
        fontName="DejaVu",
        fontSize=9.2,
        leading=13,
        textColor=INK,
        spaceAfter=8,
    )
)
styles.add(
    ParagraphStyle(
        name="TitleCustom",
        fontName="DejaVuBold",
        fontSize=23,
        leading=29,
        textColor=NAVY,
        spaceAfter=12,
    )
)
styles.add(
    ParagraphStyle(
        name="HeadingCustom",
        fontName="DejaVuBold",
        fontSize=16,
        leading=21,
        textColor=NAVY,
        spaceAfter=10,
    )
)
styles.add(
    ParagraphStyle(
        name="SubCustom",
        fontName="DejaVuBold",
        fontSize=11,
        leading=15,
        textColor=TEAL,
        spaceBefore=9,
        spaceAfter=6,
    )
)
styles.add(
    ParagraphStyle(
        name="SmallCustom",
        fontName="DejaVu",
        fontSize=7.8,
        leading=10.8,
        textColor=INK,
        spaceAfter=6,
    )
)
styles.add(
    ParagraphStyle(
        name="CellCustom", fontName="DejaVu", fontSize=8, leading=10.8, textColor=INK
    )
)
styles.add(
    ParagraphStyle(
        name="CellHead",
        fontName="DejaVuBold",
        fontSize=8,
        leading=10.8,
        textColor=colors.white,
    )
)
W = A4[0] - 84
story = []


def p(text, style="BodyCustom"):
    return Paragraph(text, styles[style])


def add(text, style="BodyCustom"):
    story.append(p(text, style))


def heading(title, description=None):
    add(title, "HeadingCustom")
    if description:
        add(description)


def table(headers, rows, widths=None, size=8):
    cells = [[p(escape(str(v)), "CellHead") for v in headers]] + [
        [p(escape(str(v)), "CellCustom") for v in row] for row in rows
    ]
    t = Table(
        cells,
        colWidths=widths or [W / len(headers)] * len(headers),
        repeatRows=1,
        hAlign="LEFT",
    )
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LINEBELOW", (0, 0), (-1, 0), 0.5, NAVY),
                ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#d6e0e9")),
            ]
        )
    )
    story.append(t)
    story.append(Spacer(1, 8))


def image(path, width=W):
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(path)).getSize()
    story.append(Image(str(path), width=width, height=width * ih / iw))
    story.append(Spacer(1, 7))


def page():
    story.append(PageBreak())


def f(v):
    return f"{float(v):.4f}"


metrics = pd.read_csv(
    ROOT / "outputs/robustness_v2/metric_comparison/before_after_all_metrics.csv"
)
comparison = pd.read_csv(ROOT / "outputs/robustness_v2/model_comparison.csv")
growth = pd.read_csv(
    ROOT / "outputs/implementation_report/matched_learning_curve_summary.csv"
)
scaling = pd.read_csv(ROOT / "outputs/robustness_v2/N_scaling_summary.csv")
selected = json.loads(
    (ROOT / "outputs/robustness_v2/selected_pipelines.json").read_text()
)
verify = json.loads((ROOT / "outputs/robustness_v2/verification.json").read_text())


def point(target, noise, model):
    return metrics[
        (metrics.target == target)
        & (metrics.noise_fraction == noise)
        & (metrics.model == model)
    ].iloc[0]


# Page 1
add("HyperGrain-AI", "TitleCustom")
add("What was implemented, and what actually improved", "HeadingCustom")
add("Implementation and growth report | NIT Raipur | 30 November 2026", "SmallCustom")
add(
    "<b>Main result:</b> the project now separates genuine learning from synthetic augmentation, selects whole pipelines using training-side validation, and offers distinct clean-accuracy and noise-robustness modes. Improvements are measured, not forced."
)
add("What changed in the actual code", "SubCustom")
table(
    ["Area", "Before", "Implemented now"],
    [
        [
            "Sample scaling",
            "Augment first; change SPXY test set at each nominal N.",
            "Split original IDs first; freeze 120 training / 30 test IDs; separate real learning and augmentation.",
        ],
        [
            "Model choice",
            "Limited preprocessing/model combinations; inconsistent neural training settings.",
            "Eight preprocessing choices, six classical model families and fold-local selection; corrected CNN pipeline retained separately.",
        ],
        [
            "Noise evidence",
            "Added variation confused with larger independent sample size.",
            "Same measured test IDs, controlled noisy copies, unchanged targets and duplicate-only training controls.",
        ],
        [
            "Reproducibility",
            "No complete parent/seed/prediction record for scaling.",
            "Central configurations, parent provenance, saved pipelines, prediction CSVs, tests and generated dashboard views.",
        ],
    ],
    [75, 163, W - 238],
)
add("Clean test spectra: single final-fit comparison", "SubCustom")
rows = []
for target in ["protein", "moisture"]:
    before = point(target, 0, "Before: original PLSR")
    robust = point(target, 0, "After: robust model")
    acc = comparison[
        (comparison.target == target)
        & (comparison.model == "AccuracySelected")
        & (comparison.noise_fraction == 0)
    ].iloc[0]
    for name, r2, rmse in [
        ("Before: original PLSR", before.Rp2_mean, before.RMSEP_mean),
        ("After: accuracy mode", acc.Rp2, acc.RMSEP),
        ("After: robust mode", robust.Rp2_mean, robust.RMSEP_mean),
    ]:
        rows.append([target.capitalize(), name, f(r2), f(rmse)])
table(["Target", "Pipeline", "Test R2", "RMSEP (pp)"], rows, [65, 250, 75, W - 390])
add(
    "<b>Honest interpretation:</b> robustness mode improves prediction under simulated noise, but sacrifices clean protein accuracy. It is not a universally better model. Before here means original PLSR rerun on the corrected fixed holdout, not the historical screenshot with changing test populations.",
    "SmallCustom",
)
page()
# Page 2
heading(
    "1. What is implemented",
    "Concrete files, methods and evaluation boundaries in the current checkout.",
)
table(
    ["File / function", "Implemented behavior"],
    [
        [
            "src/scientific_pipeline.py / run, fit_model",
            "Fixed measured holdout; nested real subset membership; fold-local transformations and augmentation; original PLSR/Ridge/SVR comparison; deterministic CNN early stopping and restored best state.",
        ],
        [
            "src/robustness.py / RobustSpectralTransform",
            "Raw, SNV, training-reference MSC, SG smoothing + SNV (15/25 points), SG first/second derivative (25 points), linear detrending + SG-SNV. SG uses cubic polynomials and 5 nm spacing.",
        ],
        [
            "src/robustness.py / select_pipeline",
            "Three-fold training-side search across preprocessing, model family and hyperparameters. Robust objective averages MSE over clean and two noisy validation scenarios. No final-test arguments enter selection.",
        ],
        [
            "src/robustness.py / build",
            "PLSR, Ridge, RBF SVR, RBF Kernel Ridge, PCA + Ridge (PCR), and ExtraTrees (64 trees). PCA and scaling are fitted inside training folds.",
        ],
        [
            "src/robustness.py / expanded, corrupt",
            "Training-only synthetic observations with unchanged parent targets; nested 150/350-row prefixes; exact duplicate controls; separate simulated noisy test copies.",
        ],
        [
            "scripts/robustness_report.py",
            "Clean-accuracy mode minimizes clean training CV RMSE. Reports every model family, genuine learning curves and clean/noisy trade-offs; does not choose a mode using test scores.",
        ],
        [
            "scripts/predict_quality.py",
            "Actual saved-model prediction from 141 spectral columns. Explicit --mode accuracy or --mode robust; no simulated prediction formula.",
        ],
        [
            "index.html / Improved Models & Noise",
            "Loads executed JSON/CSV results; target, mode and noise selectors; real/synthetic counts; metric and model comparisons.",
        ],
    ],
    [145, W - 145],
)
add("Training-selected final robust pipelines", "SubCustom")
for target in ["protein", "moisture"]:
    s = selected["final_" + target]
    add(
        f'<b>{target.capitalize()}:</b> {escape(s["preprocessing"])} + {escape(s["model"])}; {escape(json.dumps(s["params"]))}.'
    )
add(
    "Accuracy mode selects SNV + Ridge(alpha=0.01) for both final target models. The earlier CNN/LSTM/CLNet utilities were not replaced by these classical models; this extension compares six classical families. The corrected CNN is retained from the preceding study.",
    "SmallCustom",
)
page()
# Page 3
heading(
    "2. Growth with more real training samples",
    "Matched before/after subsets, the same inner-CV folds and the same 30 final test IDs. No synthetic rows. Each size uses ten seeds; the new pipeline is reselected inside each subset only.",
)
image(ROOT / "outputs/implementation_report/measured_sample_growth.png")
rows = []
for target in ["protein", "moisture"]:
    for n in [30, 60, 90, 120]:
        g = growth[(growth.target == target) & (growth.real_training_samples == n)]
        b = g[g.pipeline == "Before: original PLSR"].iloc[0]
        a = g[g.pipeline == "After: accuracy selection"].iloc[0]
        rows.append(
            [
                target.capitalize(),
                n,
                f"{b.Rp2_mean:.3f} +/- {b.Rp2_std:.3f}",
                f"{a.Rp2_mean:.3f} +/- {a.Rp2_std:.3f}",
                f"{b.RMSEP_mean:.3f} +/- {b.RMSEP_std:.3f}",
                f"{a.RMSEP_mean:.3f} +/- {a.RMSEP_std:.3f}",
            ]
        )
table(
    ["Target", "Real N", "Before R2", "After R2", "Before RMSEP", "After RMSEP"],
    rows,
    [57, 42, 98, 98, 108, W - 403],
)
for target in ["protein", "moisture"]:
    g = growth[(growth.target == target) & (growth.real_training_samples == 120)]
    b = g[g.pipeline == "Before: original PLSR"].iloc[0]
    a = g[g.pipeline == "After: accuracy selection"].iloc[0]
    reduction = 100 * (b.RMSEP_mean - a.RMSEP_mean) / b.RMSEP_mean
    add(
        f"<b>{target.capitalize()}, 120 real training samples:</b> mean RMSEP changes from {b.RMSEP_mean:.4f} to {a.RMSEP_mean:.4f} pp ({reduction:.1f}% lower).",
        "SmallCustom",
    )
add(
    "Growth is not forced to be monotonic: the new protein pipeline is slightly worse at N=30, and new moisture performance dips slightly from N=90 to N=120. Overlapping error bars and a reused small holdout limit claims of statistical significance. This ten-seed table is separate from the single final-fit table on page 1.",
    "SmallCustom",
)
page()
# Page 4
heading(
    "3. Before/after prediction under noise",
    "Original PLSR versus robustness mode, both trained on 120 real samples without training augmentation. Noise SD is relative to training spectral range; nonzero scenarios also include baseline offset and tilt.",
)
image(ROOT / "outputs/implementation_report/before_after_noise_error.png")
for target in ["protein", "moisture"]:
    add(
        target.capitalize() + ": six metrics on clean and 0.5% noise test copies",
        "SubCustom",
    )
    rows = []
    for metric in ["Rp2", "RMSEP", "MAE", "RPD", "RPIQ", "Bias"]:
        values = [
            point(target, noise, model)[metric + "_mean"]
            for noise, model in [
                (0, "Before: original PLSR"),
                (0, "After: robust model"),
                (0.005, "Before: original PLSR"),
                (0.005, "After: robust model"),
            ]
        ]
        rows.append(
            [{"Rp2": "Test R2", "Bias": "Bias (pp)"}.get(metric, metric)]
            + [f(v) for v in values]
        )
    table(
        ["Metric", "Clean before", "Clean after", "0.5% before", "0.5% after"],
        rows,
        [75, 109, 109, 109, W - 402],
    )
add(
    "Higher R2/RPD/RPIQ is better; lower RMSEP/MAE is better; bias closer to zero is better. RMSEP, MAE and bias use percentage points. RPD uses reference sample SD (ddof=1)/RMSEP; RPIQ uses reference IQR/RMSEP. Negative R2 values are retained. Ten noise seeds reuse the same 30 lots and are not ten independent external validations.",
    "SmallCustom",
)
page()
# Page 5
heading(
    "4. What N=150 / 300 / 500 means now",
    "Only 150 recorded measured samples exist. The larger nominal totals add training-only observations; they do not add independently measured wheat lots. Clean and noisy results are shown together to expose the trade-off.",
)
image(ROOT / "outputs/implementation_report/synthetic_N_tradeoffs.png")
add("Fixed 0.5% noise challenge, moderate-noise training augmentation", "SubCustom")
rows = []
for target in ["protein", "moisture"]:
    for n in [150, 300, 500]:
        method = "no_augmentation" if n == 150 else "moderate_noise"
        r = scaling[
            (scaling.target == target)
            & (scaling.selection_mode == "robust")
            & (scaling.noise_fraction == 0.005)
            & (scaling.nominal_total_N == n)
            & (scaling.augmentation == method)
        ].iloc[0]
        rows.append(
            [
                target.capitalize(),
                n,
                120,
                n - 150,
                30,
                f"{r.Rp2_mean:.3f} +/- {r.Rp2_std:.3f}",
                f"{r.RMSEP_mean:.3f} +/- {r.RMSEP_std:.3f}",
            ]
        )
table(
    [
        "Target",
        "Nominal N",
        "Real train",
        "Added train",
        "Real test",
        "Test-copy R2",
        "RMSEP (pp)",
    ],
    rows,
    [58, 50, 52, 56, 52, 121, W - 389],
)
add(
    "N=300 fits 120 real + 150 added training rows; N=500 fits 120 real + 350 added rows. Both retain the same 30 measured test IDs. Duplicate-only controls reveal that extra rows/reweighting alone need not help. Protein robust scores level off between N=300 and N=500; clean accuracy can decrease as augmentation increases.",
    "SmallCustom",
)
add(
    "N=150 uses one final training fit and ten corruption seeds. N=300/500 summaries combine ten augmentation seeds and ten corruption seeds on those same test IDs. The reported SD is simulation sensitivity, not external-population uncertainty. All methods and noise levels remain in the CSV outputs.",
    "SmallCustom",
)
page()
# Page 6
heading("5. Verification, files and how to use the work")
table(
    ["Verified item", "Recorded result"],
    [
        [
            "Automated tests",
            "45 passed. See outputs/robustness_tests.txt; additional figure checks retained in outputs/before_after_tests.txt.",
        ],
        [
            "Independent prediction audit",
            f"{verify['audits'][0]['metric_rows_verified']:,} primary metric rows and {verify['audits'][1]['metric_rows_verified']:,} accuracy-augmentation metric rows recomputed against unchanged source reference labels.",
        ],
        [
            "Saved fitted models",
            f"{verify['portable_checkpoints_verified']} portable new checkpoints checked; all fitting parents exclude final-test IDs. Earlier checkpoints remain preserved.",
        ],
        [
            "Learning evidence",
            f"{verify['accuracy_learning_fits_verified']} accuracy-learning fits verified. This report additionally reruns 80 matched PLSR baselines and saves their predictions.",
        ],
        [
            "Frozen source data",
            "150 unique recorded sample IDs, 141 bands, 950-1650 nm. Same 120/30 split and source hash as earlier corrected experiments.",
        ],
        [
            "Dashboard",
            "Live UI checks passed for both targets, model families, N accounting, noise settings and accuracy/robustness selectors.",
        ],
    ],
    [137, W - 137],
)
add("Where the implementation and evidence live", "SubCustom")
for text in [
    "Source and configuration: src/robustness.py; configs/robustness.yaml; scripts/run_robustness.py; scripts/predict_quality.py.",
    "Matched real-sample growth: outputs/implementation_report/matched_learning_curve_summary.csv and matched_baseline_predictions.csv.",
    "All candidate/model evidence: outputs/robustness_v2/training_cv_leaderboard.csv, model_comparison.csv, selected_pipelines.json and verification.json.",
    "Full six-metric before/after tables and graphs: outputs/robustness_v2/metric_comparison/.",
    "Fitted model binaries: outputs/robustness_v2/checkpoints/. The new improvement delivery ZIP includes all 424 models; Git excludes those binaries.",
]:
    add(escape(text), "SmallCustom")
add("Use the actual saved models", "SubCustom")
add(
    "Clean spectra: .venv/bin/python scripts/predict_quality.py --input spectra.csv --output predictions.csv --mode accuracy",
    "SmallCustom",
)
add(
    "Noisy acquisition scenario: use --mode robust. Input must contain the original 141 spectral columns named 950, 955, ..., 1650, in the source measurement units. Restart the dashboard with .venv/bin/python app.py.",
    "SmallCustom",
)
add("What is not established", "SubCustom")
add(
    "This is exploratory model development on a previously reported, reused 30-lot holdout. No independent external dataset, instrument-calibrated noise law, or genuine expansion to 300/500 measured lots is claimed. Source metadata still has a concentration-basis ambiguity and a device-list discrepancy. Robustness mode should not be selected using an unknown laboratory target. New independently measured lots and instrument-repeatability data are required for confirmatory validation.",
    "SmallCustom",
)
add(
    "Historical screenshot values came from a different, confounded protocol and are preserved separately. The original user-supplied PDF was not overwritten. Every result in this report comes from executed predictions/CSV outputs; no R2 value was manually adjusted.",
    "SmallCustom",
)

path = OUT / "HyperGrain_Implementation_and_Growth.pdf"


def decoration(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.setLineWidth(1)
    canvas.line(42, A4[1] - 31, A4[0] - 42, A4[1] - 31)
    canvas.setFont("DejaVu", 7.3)
    canvas.setFillColor(NAVY)
    canvas.drawString(42, A4[1] - 22, "HYPERGRAIN-AI | IMPLEMENTATION AND GROWTH")
    canvas.setFillColor(colors.HexColor("#63758b"))
    canvas.drawString(
        42,
        22,
        "Executed results | 30 November 2026 | Internal validation; external confirmation required",
    )
    canvas.drawRightString(A4[0] - 42, 22, f"{doc.page}")


SimpleDocTemplate(
    str(path),
    pagesize=A4,
    rightMargin=42,
    leftMargin=42,
    topMargin=46,
    bottomMargin=40,
    title="HyperGrain-AI: Implementation and Growth",
    author="HyperGrain-AI project",
).build(story, onFirstPage=decoration, onLaterPages=decoration)
print(path)
