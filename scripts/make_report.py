"""把 Markdown 课程设计报告转换为 docx（标题、表格、图片、代码块、列表）。

用法::

    python scripts/make_report.py --input report/课程设计报告.md --output report/课程设计报告.docx
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
CJK_FONT = "宋体"
CODE_FONT = "Consolas"


def set_run_font(run, size: float | None = None, bold: bool = False,
                 cjk: str = CJK_FONT, ascii_font: str = "Times New Roman",
                 color: RGBColor | None = None) -> None:
    run.bold = bold
    if size:
        run.font.size = Pt(size)
    run.font.name = ascii_font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), cjk)
    if color is not None:
        run.font.color.rgb = color


def add_inline(paragraph, text: str, size: float = 10.5, base_bold: bool = False) -> None:
    """解析 **加粗** 与 `代码` 行内标记。"""
    tokens = re.split(r"(\*\*.+?\*\*|`.+?`)", text)
    for token in tokens:
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(run, size, bold=True)
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(run, size, bold=base_bold, cjk=CODE_FONT, ascii_font=CODE_FONT)
        else:
            run = paragraph.add_run(token)
            set_run_font(run, size, bold=base_bold)


def add_table(document: Document, rows: list[list[str]]) -> None:
    header, body = rows[0], rows[1:]
    table = document.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for idx, cell_text in enumerate(header):
        cell = table.rows[0].cells[idx]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(paragraph, cell_text, size=9.5, base_bold=True)
    for row in body:
        cells = table.add_row().cells
        for idx, cell_text in enumerate(row[:len(header)]):
            cells[idx].text = ""
            paragraph = cells[idx].paragraphs[0]
            add_inline(paragraph, cell_text, size=9.5)


def parse_table_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def convert(markdown_path: Path, output_path: Path) -> None:
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    document = Document()

    section = document.sections[0]
    section.page_height, section.page_width = Cm(29.7), Cm(21.0)
    section.left_margin = section.right_margin = Cm(2.6)
    section.top_margin = section.bottom_margin = Cm(2.5)

    style = document.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)

    index = 0
    in_code = False
    code_buffer: list[str] = []

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                paragraph = document.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.6)
                paragraph.paragraph_format.space_after = Pt(6)
                run = paragraph.add_run("\n".join(code_buffer))
                set_run_font(run, 9, cjk=CODE_FONT, ascii_font=CODE_FONT)
                code_buffer = []
            in_code = not in_code
            index += 1
            continue
        if in_code:
            code_buffer.append(line)
            index += 1
            continue

        if not stripped:
            index += 1
            continue

        if stripped.startswith("# "):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(stripped[2:])
            set_run_font(run, 20, bold=True)
            paragraph.paragraph_format.space_after = Pt(10)
        elif stripped.startswith("## "):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = paragraph.add_run(stripped[3:])
            set_run_font(run, 14, bold=True)
            paragraph.paragraph_format.space_after = Pt(8)
        elif stripped.startswith("### "):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(8)
            run = paragraph.add_run(stripped[4:])
            set_run_font(run, 12, bold=True, cjk="黑体")
        elif stripped.startswith("#### "):
            paragraph = document.add_paragraph()
            run = paragraph.add_run(stripped[5:])
            set_run_font(run, 11, bold=True, cjk="黑体")
        elif stripped.startswith("|"):
            block = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                row = lines[index].strip()
                if not re.fullmatch(r"\|[\s:\-|]+\|", row):
                    block.append(parse_table_row(row))
                index += 1
            if block:
                add_table(document, block)
            document.add_paragraph()
            continue
        elif stripped.startswith("!["):
            match = re.match(r"!\[(.*?)\]\((.*?)\)", stripped)
            if match:
                caption, path = match.group(1), match.group(2)
                image_path = (markdown_path.parent / path).resolve()
                if image_path.exists():
                    paragraph = document.add_paragraph()
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = paragraph.add_run()
                    run.add_picture(str(image_path), width=Cm(14.5))
                    if caption:
                        cap = document.add_paragraph()
                        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        add_inline(cap, caption, size=9.5)
                else:
                    paragraph = document.add_paragraph(f"[缺失图片: {path}]")
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif re.match(r"^\d+\.\s", stripped):
            paragraph = document.add_paragraph(style="List Number")
            add_inline(paragraph, re.sub(r"^\d+\.\s", "", stripped))
        elif stripped.startswith("- "):
            paragraph = document.add_paragraph(style="List Bullet")
            add_inline(paragraph, stripped[2:])
        else:
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.first_line_indent = Pt(21)
            paragraph.paragraph_format.line_spacing = 1.4
            add_inline(paragraph, stripped)
        index += 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    print(f"已生成 {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Markdown 报告转 docx")
    parser.add_argument("--input", default="report/课程设计报告.md")
    parser.add_argument("--output", default="report/课程设计报告.docx")
    args = parser.parse_args()
    convert(ROOT / args.input if not Path(args.input).is_absolute() else Path(args.input),
            ROOT / args.output if not Path(args.output).is_absolute() else Path(args.output))


if __name__ == "__main__":
    main()
