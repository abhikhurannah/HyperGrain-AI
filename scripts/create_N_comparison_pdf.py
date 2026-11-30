"""Append a two-page, matched nominal-N comparison to the implementation report."""

from pathlib import Path
import hashlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Table,
    TableStyle,
    Image,
    Spacer,
    PageBreak,
)
from reportlab.lib.utils import ImageReader
from pypdf import PdfReader, PdfWriter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output/pdf"
DATA = ROOT / "outputs/implementation_report/nominal_N_comparison"
FONT = next(
    (ROOT / ".venv/lib").glob("python*/site-packages/matplotlib/mpl-data/fonts/ttf")
)
pdfmetrics.registerFont(TTFont("DV", str(FONT / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DVB", str(FONT / "DejaVuSans-Bold.ttf")))
styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(name="B", fontName="DV", fontSize=9, leading=12.5, spaceAfter=8)
)
styles.add(
    ParagraphStyle(
        name="H",
        fontName="DVB",
        fontSize=18,
        leading=23,
        spaceAfter=10,
        textColor=colors.HexColor("#173e61"),
    )
)
styles.add(ParagraphStyle(name="C", fontName="DV", fontSize=8, leading=10.8))
styles.add(
    ParagraphStyle(
        name="CH", fontName="DVB", fontSize=8, leading=10.8, textColor=colors.white
    )
)
W = A4[0] - 84
story = []
s = pd.read_csv(DATA / "before_after_N_summary.csv")
for index, target in enumerate(["protein", "moisture"]):
    if index:
        story.append(PageBreak())
    story.append(
        Paragraph(
            target.capitalize() + ": before and after at N = 150, 300, 500", styles["H"]
        )
    )
    story.append(
        Paragraph(
            "The real training count stays at 120 and the same 30 measured test IDs are retained. N=300 adds 150 synthetic training rows; N=500 adds 350. These are not 300/500 independently measured lots.",
            styles["B"],
        )
    )
    path = DATA / f"{target}_growth_before_after_N.png"
    iw, ih = ImageReader(str(path)).getSize()
    story.append(Image(str(path), width=W, height=W * ih / iw))
    story.append(Spacer(1, 8))
    headers = [
        "Nominal N",
        "Test spectra",
        "Before R2",
        "After R2",
        "Before RMSEP",
        "After RMSEP",
    ]
    rows = []
    for noise in [0, 0.005]:
        for n in [150, 300, 500]:
            g = s[
                (s.target == target) & (s.noise_fraction == noise) & (s.nominal_N == n)
            ]
            b = g[g.pipeline == "Before: original PLSR"].iloc[0]
            a = g[g.pipeline == "After: robust pipeline"].iloc[0]

            def value(r, m):
                if pd.isna(r[m + "_std"]):
                    return f"{r[m+'_mean']:.3f} (single)"
                return f"{r[m+'_mean']:.3f} +/- {r[m+'_std']:.3f}"

            rows.append(
                [
                    n,
                    "Clean" if noise == 0 else "0.5% noise",
                    value(b, "Rp2"),
                    value(a, "Rp2"),
                    value(b, "RMSEP"),
                    value(a, "RMSEP"),
                ]
            )
    cells = [[Paragraph(v, styles["CH"]) for v in headers]] + [
        [Paragraph(str(v), styles["C"]) for v in row] for row in rows
    ]
    table = Table(
        cells, colWidths=[50, 69, 94, 94, 102, W - 409], repeatRows=1, hAlign="LEFT"
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#173e61")),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [colors.white, colors.HexColor("#edf3f8")],
                ),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "Before: original PLSR parameters selected using clean training CV. After: robust pipeline selected using training-side clean/noisy CV. Parameters are frozen before the N comparison; at N=300/500 both pipelines are refitted on identical moderately perturbed parent-derived training rows. No labels or test IDs change. This is a corrected-protocol comparison, not a reproduction of the historical screenshot.",
            styles["B"],
        )
    )
    story.append(
        Paragraph(
            "Values are mean +/- sample SD; RMSEP uses percentage points. At N=150 there is one fitting run (clean SD is undefined and plotted as no error bar). At N=300/500 there are ten augmentation seeds. Nonzero test challenges additionally use ten corruption seeds, including baseline offset and tilt. Repeated copies of the same 30 test lots do not provide independent external validation.",
            styles["B"],
        )
    )


def decorate(c, d):
    c.setFont("DV", 8)
    c.setFillColor(colors.HexColor("#63758b"))
    c.drawString(
        42, 22, "HyperGrain-AI | Matched nominal-N addendum | 30 November 2026"
    )
    c.drawRightString(A4[0] - 42, 22, str(d.page + 6))


addendum = OUT / "HyperGrain_Different_N_Addendum.pdf"
SimpleDocTemplate(
    str(addendum),
    pagesize=A4,
    leftMargin=42,
    rightMargin=42,
    topMargin=40,
    bottomMargin=40,
).build(story, onFirstPage=decorate, onLaterPages=decorate)
assert len(PdfReader(str(addendum)).pages) == 2
original = OUT / "HyperGrain_Implementation_and_Growth.pdf"
digest = hashlib.sha256(original.read_bytes()).hexdigest()
writer = PdfWriter()
for path in [original, addendum]:
    for page in PdfReader(str(path)).pages:
        writer.add_page(page)
combined = OUT / "HyperGrain_Implementation_and_Growth_with_N_Comparison.pdf"
with combined.open("wb") as f:
    writer.write(f)
assert len(PdfReader(str(combined)).pages) == 8
assert hashlib.sha256(original.read_bytes()).hexdigest() == digest
print(combined)
