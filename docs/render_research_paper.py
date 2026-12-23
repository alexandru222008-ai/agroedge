"""Render the stand-folder research paper from editable Markdown."""
from pathlib import Path
import argparse
import re
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
TEAL = colors.HexColor("#163e39")
MUTED = colors.HexColor("#58736b")
REG, BOLD = "Times-Roman", "Times-Bold"
for directory in ("/usr/share/fonts/truetype/liberation2", "/usr/share/fonts/truetype/liberation", "/usr/share/fonts/truetype/dejavu"):
    path = Path(directory)
    names = ("DejaVuSerif.ttf", "DejaVuSerif-Bold.ttf") if "dejavu" in directory else ("LiberationSerif-Regular.ttf", "LiberationSerif-Bold.ttf")
    if all((path/name).exists() for name in names):
        pdfmetrics.registerFont(TTFont("PaperSerif", str(path/names[0])))
        pdfmetrics.registerFont(TTFont("PaperSerifBold", str(path/names[1])))
        pdfmetrics.registerFontFamily("PaperSerif", normal="PaperSerif", bold="PaperSerifBold")
        REG, BOLD = "PaperSerif", "PaperSerifBold"
        break

def inline(text):
    text = escape(text).replace("−", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`([^\n`]+)`", r"<font face='Courier'>\1</font>", text)

def render(source, output):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("PaperTitle", fontName=BOLD, fontSize=20, leading=24, textColor=TEAL, spaceAfter=15))
    styles.add(ParagraphStyle("PaperH1", fontName=BOLD, fontSize=15, leading=18, textColor=TEAL, spaceBefore=15, spaceAfter=6, keepWithNext=True))
    styles.add(ParagraphStyle("PaperH2", fontName=BOLD, fontSize=12, leading=15, textColor=TEAL, spaceBefore=9, spaceAfter=5, keepWithNext=True))
    styles.add(ParagraphStyle("PaperBody", fontName=REG, fontSize=12, leading=16, spaceAfter=8, splitLongWords=True))
    styles.add(ParagraphStyle("PaperCell", fontName=REG, fontSize=9, leading=11, splitLongWords=True))
    styles.add(ParagraphStyle("PaperHeadCell", fontName=BOLD, fontSize=9, leading=11, textColor=colors.white, splitLongWords=True))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    story = []
    lines = Path(source).read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if not rows:
                continue
            n = len(rows[0])
            table_rows = [[Paragraph(inline(c), styles["PaperHeadCell" if r == 0 else "PaperCell"]) for c in row] for r, row in enumerate(rows)]
            width = A4[0] - 88
            widths = [width * 0.22] + [width * 0.78 / (n - 1)] * (n - 1) if n > 1 else [width]
            if n == 7:
                widths = [width*f for f in (.20,.115,.12,.20,.12,.125,.12)]
            t = Table(table_rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
            t.setStyle(TableStyle([("BACKGROUND", (0,0), (-1,0), TEAL), ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.HexColor("#edf4f1"), colors.white]), ("VALIGN", (0,0), (-1,-1), "TOP"), ("TOPPADDING",(0,0),(-1,-1),6), ("BOTTOMPADDING",(0,0),(-1,-1),6), ("LINEBELOW",(0,0),(-1,-1),0.25,colors.HexColor("#c7d7d1"))]))
            story.extend([t, Spacer(1, 8)])
            continue
        for prefix, name in [("### ", "PaperH2"), ("## ", "PaperH1"), ("# ", "PaperTitle")]:
            if line.startswith(prefix):
                story.append(Paragraph(inline(line[len(prefix):]), styles[name]))
                break
        else:
            story.append(Paragraph(inline(line), styles["PaperBody"]))
        i += 1

    def page(c, doc):
        c.setStrokeColor(TEAL)
        c.line(44, A4[1]-35, A4[0]-44, A4[1]-35)
        c.setFillColor(MUTED)
        c.setFont("Helvetica", 9)
        c.drawString(44, A4[1]-26, "AGROEDGE  |  RESEARCH PAPER")
        c.drawRightString(A4[0]-44, 27, f"Page {doc.page}")

    doc = SimpleDocTemplate(str(output), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=49, bottomMargin=43, title="AgroEdge research paper", author="Alexandru Arhirii (AI-assisted draft)")
    doc.build(story, onFirstPage=page, onLaterPages=page)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=ROOT/"docs/FULL_RESEARCH_PAPER.md")
    parser.add_argument("--output", type=Path, default=ROOT/"docs/deliverables/AgroEdge_Full_Research_Paper.pdf")
    args = parser.parse_args()
    render(args.source, args.output)
