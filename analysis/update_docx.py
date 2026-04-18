from docx import Document
from pathlib import Path
import os


DOC_PATH = Path("/home/siton02/md0/crf/wfw/thesis_chapters_3_4.docx")


def remove_paragraph(paragraph):
    element = paragraph._element
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def drop_legacy_section(document, title="4.9 高级可视化分析"):
    start_idx = None
    for idx, paragraph in enumerate(document.paragraphs):
        if paragraph.text.strip() == title:
            start_idx = idx
            break

    if start_idx is None:
        return False

    for paragraph in list(document.paragraphs[start_idx:]):
        remove_paragraph(paragraph)
    return True


def main():
    if not DOC_PATH.exists():
        raise FileNotFoundError(f"docx not found: {DOC_PATH}")

    doc = Document(str(DOC_PATH))
    removed = drop_legacy_section(doc)
    doc.save(str(DOC_PATH))

    print(f"Updated docx saved: {DOC_PATH}")
    print(f"File size: {os.path.getsize(DOC_PATH) / 1024:.0f} KB")
    if removed:
        print("Removed legacy section: 4.9 高级可视化分析")
    else:
        print("No legacy 4.9 section found; advanced figures should be generated directly by gen_thesis_docx.py")


if __name__ == "__main__":
    main()
