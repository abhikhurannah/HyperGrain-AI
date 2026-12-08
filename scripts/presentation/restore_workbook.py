"""Restore the original embedded workbook lost during Artifact Tool import/export."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import xml.etree.ElementTree as E

root = Path.cwd()
candidate = root / ".presentation-build/candidate.pptx"
with ZipFile(candidate) as z:
    parts = {n: z.read(n) for n in z.namelist()}
with ZipFile(
    root / "presentations/HyperGrain_AI_Minor_Project_Original.pptx"
) as source:
    parts["ppt/embeddings/Microsoft_Excel_Sheet1.xlsx"] = source.read(
        "ppt/embeddings/Microsoft_Excel_Sheet1.xlsx"
    )
    chart = E.fromstring(parts["ppt/slides/charts/chart1.xml"])
    cns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
    original_chart = E.fromstring(source.read("ppt/charts/chart1.xml"))
    chart.append(original_chart.find("c:externalData", cns))
    # Refresh the original chart cache to the exact source workbook value.
    # This preserves its displayed 0.8311 while retaining spreadsheet precision.
    for ref in chart.findall(".//c:numRef", cns):
        formula = ref.find("c:f", cns)
        if formula is not None and formula.text == "Sheet1!$B$2:$B$4":
            ref.find('c:numCache/c:pt[@idx="1"]/c:v', cns).text = "0.8310999999999999"
    E.register_namespace("c", cns["c"])
    E.register_namespace(
        "r", "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    )
    parts["ppt/slides/charts/chart1.xml"] = E.tostring(
        chart, encoding="utf-8", xml_declaration=True
    )
    rel = E.fromstring(source.read("ppt/charts/_rels/chart1.xml.rels"))
    for entry in rel:
        if entry.attrib.get("Type", "").endswith("/package"):
            entry.set("Target", "../../embeddings/Microsoft_Excel_Sheet1.xlsx")
    E.register_namespace(
        "", "http://schemas.openxmlformats.org/package/2006/relationships"
    )
    parts["ppt/slides/charts/_rels/chart1.xml.rels"] = E.tostring(
        rel, encoding="utf-8", xml_declaration=True
    )
types = E.fromstring(parts["[Content_Types].xml"])
ns = "http://schemas.openxmlformats.org/package/2006/content-types"
if not any(x.attrib.get("Extension") == "xlsx" for x in types):
    E.SubElement(
        types,
        "{" + ns + "}Default",
        Extension="xlsx",
        ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
E.register_namespace("", ns)
parts["[Content_Types].xml"] = E.tostring(types, encoding="utf-8", xml_declaration=True)
with ZipFile(
    root / ".presentation-build/candidate-restored.pptx", "w", ZIP_DEFLATED
) as z:
    for n, b in parts.items():
        z.writestr(n, b)
print("Restored the byte-identical original workbook and its chart relationship")
