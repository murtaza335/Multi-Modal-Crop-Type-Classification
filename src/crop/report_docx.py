"""Write the parsed report blocks (scripts/08_build_report.py) to a Word document."""

import re
from copy import deepcopy
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Calibri"
INK, ACCENT, MUTED = RGBColor(0x19, 0x19, 0x19), RGBColor(0x17, 0x57, 0xAC), RGBColor(0x55, 0x55, 0x55)
TEXT_WIDTH_CM = 16.0


def write_docx(blocks: list[dict], path: Path, title: str, authors: str) -> None:
    doc = Document()
    _setup(doc)
    doc.core_properties.title, doc.core_properties.author = title, authors
    doc.core_properties.comments = ""
    for block in blocks:
        kind = block["kind"]
        if kind == "title":
            doc.add_paragraph(block["text"], style="Title")
        elif kind == "authors":
            p = doc.add_paragraph()
            _inline(p, block["text"])
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
        elif kind == "heading":
            doc.add_heading(block["text"], level=block["level"])
        elif kind == "bullets":
            for item in block["items"]:
                _inline(doc.add_paragraph(style="List Bullet"), item)
        elif kind == "pagebreak":
            doc.add_page_break()
        elif kind == "table":
            _caption(doc, block, keep_next=True)
            _table(doc, block["frame"])
        elif kind == "figure":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(6), Pt(4)
            shape = p.add_run().add_picture(
                str(block["path"]), width=Cm(TEXT_WIDTH_CM * block["width"] / 100)
            )
            shape._inline.docPr.set("descr", block["caption"])
            _caption(doc, block)
        else:
            _inline(doc.add_paragraph(), block["text"])
    doc.save(path)


def _setup(doc) -> None:
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(2.5)
    section.top_margin = section.bottom_margin = Cm(2.2)
    spec = {
        "Normal": (11, False, INK, 0, 6),
        "Title": (18, True, INK, 0, 8),
        "Heading 1": (15, True, ACCENT, 16, 6),
        "Heading 2": (12.5, True, ACCENT, 12, 4),
        "List Bullet": (11, False, INK, 0, 3),
        "Caption": (9.5, False, MUTED, 6, 4),
    }
    for name, (size, bold, color, before, after) in spec.items():
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.bold = FONT, Pt(size), bold
        style.font.color.rgb = color
        _drop_theme(style.element.rPr.find(qn("w:color")))
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        _drop_theme(fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            fonts.set(qn(attr), FONT)
        style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(before), Pt(after)
        style.paragraph_format.line_spacing = 1.1
        link = style.element.find(qn("w:link"))
        if link is not None:
            for other in doc.styles.element.findall(qn("w:style")):
                if other.get(qn("w:styleId")) == link.get(qn("w:val")):
                    other.remove(other.rPr)
                    other.append(deepcopy(style.element.rPr))
    defaults = doc.styles.element.find(".//" + qn("w:rPrDefault")).find(".//" + qn("w:rFonts"))
    _drop_theme(defaults)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        defaults.set(qn(attr), FONT)
    doc.settings.element.find(qn("w:zoom")).set(qn("w:percent"), "100")
    title = doc.styles["Title"]
    title.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    border = title.element.pPr.find(qn("w:pBdr"))
    if border is not None:
        title.element.pPr.remove(border)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(footer, "PAGE")


def _drop_theme(element) -> None:
    """Theme fonts and colours would override the explicit ones."""
    for attr in list(element.attrib):
        if "theme" in attr.rsplit("}", 1)[-1].lower():
            del element.attrib[attr]


def _field(paragraph, code: str, shown: str = "1") -> None:
    """Insert a Word field with its current value, so viewers that do not update fields still show it."""
    for kind, value in (("begin", ""), ("instr", code), ("separate", ""), ("text", shown), ("end", "")):
        run = paragraph.add_run(value if kind == "text" else "")
        if kind == "instr":
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = f" {value} "
            run._r.append(element)
        elif kind != "text":
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
            run._r.append(element)


def _caption(doc, block: dict, keep_next: bool = False) -> None:
    p = doc.add_paragraph(style="Caption")
    label, number = block["label"].split(" ")
    p.add_run(f"{label} ").bold = True
    _field(p, f"SEQ {label} \\* ARABIC", number)
    p.add_run(". ").bold = True
    _inline(p, block["caption"])
    p.paragraph_format.keep_with_next = keep_next
    if not keep_next:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(0), Pt(10)


def _inline(paragraph, text: str) -> None:
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|https://[^\s)]+)", text):
        if part.startswith("**"):
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("*") and len(part) > 2:
            paragraph.add_run(part[1:-1]).italic = True
        elif part.startswith("https://"):
            _link(paragraph, part)
        elif part.startswith("`"):
            paragraph.add_run(part[1:-1]).font.name = "Consolas"
        elif part:
            paragraph.add_run(part)


def _link(paragraph, url: str) -> None:
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True))
    run = paragraph.add_run(url)
    run.font.color.rgb = ACCENT
    link.append(run._r)
    paragraph._p.append(link)


def _table(doc, frame: pd.DataFrame) -> None:
    rows = [list(frame.columns), *frame.astype(str).to_numpy().tolist()]
    table = doc.add_table(rows=len(rows), cols=len(frame.columns))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    size = 8 if len(rows) > 30 else 9
    # Column widths follow the longest cell; long text columns are capped and wrap.
    need = [
        min(max(max(len(r[c]) for r in rows[1:]), max(map(len, rows[0][c].split())), 5), 34) + 2
        for c in range(len(rows[0]))
    ]
    widths = [Cm(TEXT_WIDTH_CM * n / sum(need)) for n in need]
    for grid, width in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), widths, strict=True):
        grid.set(qn("w:w"), str(int(width.twips)))
    for i, (row, values) in enumerate(zip(table.rows, rows, strict=True)):
        props = row._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        if i == 0:
            props.append(OxmlElement("w:tblHeader"))
        for c, (cell, value) in enumerate(zip(row.cells, values, strict=True)):
            cell.width = widths[c]
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(1 if size == 8 else 2)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = len(rows) <= 30 and i < len(rows) - 1
            run = p.add_run(value)
            run.font.size, run.bold = Pt(size), i == 0
            if i in (0, len(rows) - 1):
                _borders(cell, top=i == 0, heavy=True)
            else:
                _borders(cell, top=False, heavy=False)
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(4)
    after.paragraph_format.line_spacing = 0.6


def _borders(cell, top: bool, heavy: bool) -> None:
    borders = OxmlElement("w:tcBorders")
    for edge in (["top"] if top else []) + ["bottom"]:
        line = OxmlElement(f"w:{edge}")
        for key, value in (
            ("val", "single"),
            ("sz", "8" if heavy else "4"),
            ("space", "0"),
            ("color", "555555" if heavy else "DDDDDD"),
        ):
            line.set(qn(f"w:{key}"), value)
        borders.append(line)
    cell._tc.get_or_add_tcPr().append(borders)
