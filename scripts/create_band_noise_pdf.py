"""Create the five-page N/noise report from executed result files."""

from pathlib import Path
from xml.sax.saxutils import escape
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Table,
    TableStyle,
    Image,
    Spacer,
    PageBreak,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/band_noise_v2"
OUT = ROOT / "output/pdf/HyperGrain_Band_Selection_Noise_Report.pdf"
fonts = next(
    (ROOT / ".venv/lib").glob("python*/site-packages/matplotlib/mpl-data/fonts/ttf")
)
for name, file in [("DV", "DejaVuSans.ttf"), ("DVB", "DejaVuSans-Bold.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
pdfmetrics.registerFontFamily(
    "DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB"
)
NAVY = colors.HexColor("#173e61")
TEAL = colors.HexColor("#087f75")
LIGHT = colors.HexColor("#edf3f8")
W = A4[0] - 84
styles = getSampleStyleSheet()
for name, font, size, leading, color in [
    ("B", "DV", 9, 12.5, NAVY),
    ("H", "DVB", 17, 22, NAVY),
    ("S", "DVB", 11, 15, TEAL),
    ("C", "DV", 7.3, 9.8, NAVY),
    ("CH", "DVB", 7.3, 9.8, colors.white),
    ("Small", "DV", 7.7, 10.5, NAVY),
]:
    styles.add(
        ParagraphStyle(
            name=name,
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=color,
            spaceAfter=6,
        )
    )
story = []


def p(t, s="B"):
    return Paragraph(t, styles[s])


def add(t, s="B"):
    story.append(p(t, s))


def table(head, rows, widths=None):
    cells = [[p(escape(str(v)), "CH") for v in head]] + [
        [p(escape(str(v)), "C") for v in row] for row in rows
    ]
    t = Table(
        cells,
        colWidths=widths or [W / len(head)] * len(head),
        repeatRows=1,
        hAlign="LEFT",
    )
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([t, Spacer(1, 7)])


def image(name, width=W):
    path = DATA / "publication_figures" / name
    w, h = ImageReader(str(path)).getSize()
    story.extend([Image(str(path), width=width, height=width * h / w), Spacer(1, 6)])


def page():
    story.append(PageBreak())


def f(x):
    return f"{float(x):.4f}"


def label(task):
    return task.split("_")[1].title()


summary = pd.read_csv(DATA / "N_noise_summary.csv")
compare = pd.read_csv(DATA / "before_after.csv")
nested = pd.read_csv(DATA / "nested_CV_summary.csv")
selected = json.loads((DATA / "selections.json").read_text())
meta = json.loads((DATA / "metadata.json").read_text())
verify = json.loads((DATA / "verification.json").read_text())

add("HyperGrain-AI: band selection and noise", "H")
add("Executed model extension | 1 December 2026", "S")
add(
    "New preprocessing and wavelength-selection methods were trained for wheat protein and moisture. The experiments compare nominal N=150, 300, 500 and 750 while preserving the same 120 measured training samples and 30 measured test samples."
)
add("What N actually counts", "S")
table(
    [
        "Nominal total N",
        "Measured train",
        "Augmented train",
        "Total fitted rows",
        "Fixed test",
    ],
    [[n, 120, n - 150, n - 30, 30] for n in [150, 300, 500, 750]],
)
add(
    "Nominal N includes all 150 original measured observations plus added training copies. Synthetic rows retain the parent reference value. These runs do not provide 300-750 independently measured wheat samples.",
    "Small",
)
add("Before and after at nominal N=500, 0.5% simulated noise", "S")
rows = []
for _, r in compare[
    (compare.nominal_total_N == 500) & (compare.noise_fraction == 0.005)
].iterrows():
    rows.append(
        [
            label(r.task),
            f(r.Rp2_mean_before),
            f(r.Rp2_mean_after),
            f(r.RMSEP_mean_before),
            f(r.RMSEP_mean_after),
            f"{r.RMSEP_reduction_percent:.1f}%",
        ]
    )
table(
    [
        "Target",
        "Before R2",
        "After R2",
        "Before RMSEP",
        "After RMSEP",
        "Error reduction",
    ],
    rows,
)
add(
    "Before is the earlier raw-PCA denoising policy retuned inside the applicable measured training subset, then fitted with the same augmentation budget. After is selected by the new training-only clean/noisy CV objective. All-band controls are included separately.",
    "Small",
)
add("Training-selected final pipelines", "S")
table(
    ["Target", "Preprocessing", "Band policy", "Regressor"],
    [
        [
            label(t),
            selected[t + "__final"]["after"]["preprocessing"],
            selected[t + "__final"]["after"]["bands"],
            selected[t + "__final"]["after"]["model"]
            + " "
            + str(selected[t + "__final"]["after"]["params"]),
        ]
        for t in ["wheat_protein", "wheat_moisture"]
    ],
    [65, 105, 85, W - 255],
)
add(
    "Band selection is optional: an all-band winner is retained when training validation favors it. No test score is used to choose a band policy or nominal N. This is an exploratory extension on a previously exposed holdout, including a preliminary search before expanding the retained PCA ranks. External validation is still required.",
    "Small",
)
page()

add("1. Implemented preprocessing and band methods", "H")
table(
    ["Preprocessing branch", "Actual operation"],
    [
        [
            "PCA reconstruction",
            "Ranks 8, 12, 16 or 20 where configured. Fit PCA to measured training rows, reconstruct spectra, then use raw spectra, SNV, MSC or an SG first derivative (21 channels, degree 3).",
        ],
        [
            "Quadratic EMSC",
            "Training mean spectrum plus constant, linear and quadratic baseline terms; optional 21-channel SG smoothing. Row-specific baseline and multiplicative coefficients are estimated without target labels.",
        ],
        [
            "Detrend + SNV",
            "Remove each spectrum's linear trend, apply SG smoothing (31 channels, degree 3), then SNV.",
        ],
        [
            "Gaussian + SNV",
            "Gaussian smoothing with sigma=3 channels, followed by SNV.",
        ],
        [
            "Median + SG + SNV",
            "Five-channel median filter, 21-channel SG smoothing, then SNV.",
        ],
    ],
    [112, W - 112],
)
table(
    ["Band selector", "Actual selection rule"],
    [
        [
            "All bands",
            "Retain all 141 physical wavelength columns; a control and a selectable candidate.",
        ],
        [
            "F-score: 20 / 50",
            "Rank physical bands by univariate linear regression F-statistic on measured training labels.",
        ],
        [
            "Mutual information: 20",
            "Select 20 bands by training-only continuous-target mutual information.",
        ],
        [
            "VIP: 20",
            "Fit an 8-component training-only PLS model on standardized measured spectra and target; select the 20 highest variable-importance scores.",
        ],
        [
            "Interval filter: about 28",
            "Partition into nonoverlapping 7-band intervals; retain the four with highest mean training F-score. A shorter edge interval can yield fewer than 28 bands. This is a filter, not full interval PLS.",
        ],
        [
            "Spaced correlation: 20",
            "Greedily rank training F-scores, enforcing a minimum 4-channel separation. This is a spacing filter, not the successive projections algorithm.",
        ],
    ],
    [112, W - 112],
)
add("Selection and noise augmentation", "S")
add(
    f'{meta["candidate_count_per_search"]} candidates per search: 11 preprocessing branches, 7 band policies and 7 PLSR/Ridge/SVR settings. Three measured-parent inner folds evaluate two augmentation ratios and five noise levels. A candidate must keep clean CV RMSE within 1.5 times the best clean candidate; eligible candidates minimize mean validation MSE across all scenarios.',
    "Small",
)
add(
    "Augmented spectra are generated only after splitting measured parents. Copies use Gaussian SD 0.1%, 0.3%, 0.5% or 1.0% of the calibration spectral range, plus random offset and tilt SD 0.2%. Targets are unchanged. References, PCA, supervised band scores and input scaling are fitted on original measured training rows for the new pipelines. Regressors and target scaling fit the expanded calibration rows.",
    "Small",
)
page()

add("2. Growth across nominal N", "H")
image("N_scaling_before_after.png")
add("Fixed-test results at 0.5% Gaussian noise plus baseline variation", "S")
rows = []
for _, r in compare[compare.noise_fraction == 0.005].iterrows():
    rows.append(
        [
            label(r.task),
            int(r.nominal_total_N),
            f(r.Rp2_mean_before),
            f(r.Rp2_mean_after),
            f(r.RMSEP_mean_before),
            f(r.RMSEP_mean_after),
        ]
    )
table(
    ["Target", "Nominal N", "Before R2", "After R2", "Before RMSEP", "After RMSEP"],
    rows,
)
add(
    "Points average three augmentation seeds and five challenge seeds at nonzero noise. Clean points use the three augmentation seeds. Error bars show variation over these repeated simulations, not independent test populations. At N=150 no training rows are added, so repeated training seeds reproduce the same fitted model.",
    "Small",
)
add(
    "Larger N can help, saturate or hurt because it changes the weighting of noisy copies of the same 120 parents. The figures retain decreases and negative R2 rather than clipping them. These curves are augmentation-budget curves, not learning curves for newly collected measurements.",
    "Small",
)
page()

add("3. Noise response and additional metrics", "H")
image("noise_before_after.png")
add("After model, nominal N=500: all noise levels", "S")
rows = []
for _, r in summary[
    (summary.nominal_total_N == 500) & (summary.policy == "After: selected bands")
].iterrows():
    rows.append(
        [
            label(r.task),
            f"{r.noise_fraction*100:g}%",
            f(r.Rp2_mean),
            f(r.RMSEP_mean),
            f(r.MAE_mean),
            f(r.RPD_mean),
        ]
    )
table(["Target", "Noise SD", "R2", "RMSEP", "MAE", "RPD"], rows)
add(
    "RMSEP = root mean squared prediction error; MAE = mean absolute error; R2 = 1 - squared prediction error / reference variation; RPD = sample reference SD / RMSEP. Full CSV files also retain RPIQ (reference IQR / RMSEP), signed bias and simulation SD. Units are the source's reported composition scale. R2 is regression fit, not classification accuracy.",
    "Small",
)
add(
    "Noise is a simulation, not a measured instrument noise distribution. Pure Gaussian results in the earlier nutrition report are not directly comparable because this challenge also adds baseline offset and tilt. Clean accuracy and high-noise performance can move in opposite directions; no universal noise immunity is claimed.",
    "Small",
)
page()

add("4. Nested validation, wavelengths and verification", "H")
add(
    "Three outer folds repeat the complete training-only selection. The table averages challenge seeds within each fold before summarizing folds. N labels below are full-data-equivalent augmentation ratios; each outer fold uses 80 measured calibration and 40 validation observations.",
    "Small",
)
rows = []
for _, r in nested[
    (nested.nominal_total_N == 500) & (nested.noise_fraction == 0.005)
].iterrows():
    rows.append(
        [
            label(r.task),
            r.policy,
            f"{r.Rp2_mean:.3f} +/- {r.Rp2_std:.3f}",
            f"{r.RMSEP_mean:.3f} +/- {r.RMSEP_std:.3f}",
        ]
    )
table(
    ["Target", "Policy", "Outer-fold R2", "Outer-fold RMSEP"],
    rows,
    [60, 150, 145, W - 355],
)
image("selected_wavelengths.png")
add(
    f'Independent reconstruction audit: {verify["metric_rows_recomputed"]:,} metric rows, {verify["prediction_rows"]:,} saved predictions and {verify["model_artifacts"]} fitted artifacts. All inner/outer parent sets are disjoint, references and band scores use calibration rows, targets match the unchanged source, and synthetic parents exclude test IDs.',
    "Small",
)
add(
    (ROOT / "outputs/band_noise_tests.txt").read_text().strip().splitlines()[-1],
    "Small",
)
add("Reproduce and use", "S")
add(
    ".venv/bin/python scripts/run_band_noise.py<br/>.venv/bin/python scripts/verify_band_noise.py<br/>.venv/bin/python scripts/report_band_noise.py<br/>.venv/bin/python scripts/predict_band_noise.py --task wheat_protein --input spectra.csv --output predictions.csv --n 500",
    "Small",
)
add(
    "Run training into a fresh output directory. Exact selected wavelengths and CV scores are retained as CSV. The new dashboard tab compares all N/noise conditions. Source data and the frozen split are inherited from the existing wheat project. No new independent wheat chemistry measurements were obtained.",
    "Small",
)
add(
    "Method references: scikit-learn feature-selection documentation (F-score and mutual information): https://scikit-learn.org/stable/modules/feature_selection.html ; polynomial EMSC: Liland et al., Model-based pre-processing in Raman spectroscopy of biological samples, DOI 10.1002/jrs.4886. These sources describe methods, not validation of this trained wheat model.",
    "Small",
)


def footer(canvas, doc):
    canvas.setStrokeColor(TEAL)
    canvas.line(42, A4[1] - 30, A4[0] - 42, A4[1] - 30)
    canvas.setFont("DV", 6.5)
    canvas.setFillColor(NAVY)
    canvas.drawString(
        42,
        23,
        "1 December 2026 | HyperGrain-AI | Exploratory measured-holdout benchmark",
    )
    canvas.drawRightString(A4[0] - 42, 23, str(doc.page))


SimpleDocTemplate(
    str(OUT), pagesize=A4, rightMargin=42, leftMargin=42, topMargin=44, bottomMargin=42
).build(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
