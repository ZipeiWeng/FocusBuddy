"""Build and render an explicitly unfinished, local-only coursework report.

Input: the English Markdown draft and optional JSON build/evidence metadata.
Output: a new private coursework_draft_<uuid> directory. Never uploads, starts
devices, reads credentials, runs training, or writes over an existing artifact.
ReportLab, pypdf and Poppler are needed; bundled runtime dependencies are used
when available. This command cannot remove the DRAFT designation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path


DEFAULT_EVIDENCE = {
    "E1": "data/Camera/comparison_exports/coverage_audit_20261209T165203Z_cff8b1e927d1/audit.json",
    "E2": "data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_1c759f9e3bb547aa/human_reviews/review_a332c1762533/evaluations/quick_evaluation_24accab8988b/summary.json",
    "E3": "data/Camera/cameraActivityDataCollection/ai_value_studies/studies/ai_value_b3afa28cba7340f7/human_reviews/review_fc68d90aa289/evaluations/quick_evaluation_89993f3b68de/summary.json",
    "E4": "data/Camera/cameraActivityDataCollection/ai_value_engineering_checks/studies/ai_value_bcecae7b91f04071/captures/run_655ba311409d/engineering_audit.json",
    "E4-cloud": "data/Camera/comparison_exports/sol61_max_trial_20261209T144748Z_464445a9/audit.json",
    "E5": "docs/focusbuddy_live_fusion_acceptance_2026-12-10.md",
    "E6": "data_fusion/focus_task_relevance.md",
    "E7": "tests/fixtures/focus_acceptance_final_run.json",
    "E8": "docs/focusbuddy_c_release_2026-12-10.md",
    "E9": "docs/focusbuddy_evidence_catalog_2026-12-10.md",
    "E10": "scripts/run_loopy.py",
}
CONFIG_KEYS = {"input_markdown", "author", "cid", "submission_links", "evidence_files"}


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def ascii_punctuation(text):
    replacements = {"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
        "\u2014": " - ", "\u2212": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"',
        "\u201d": '"', "\u00a0": " ", "\u2192": " -> ", "\u00d7": " x ",
        "\u2264": "<=", "\u2265": ">=", "\u2229": " intersection ", "\u00b7": " / "}
    for before, after in replacements.items():
        text = text.replace(before, after)
    return text


def inline(text):
    text = ascii_punctuation(text)
    text = re.sub(r"\[INSERT ACTUAL PLAN SHA AND RESULT PATH AFTER EXECUTION\]", "NOT YET PROVIDED", text)
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<font name='FBRegular'>\1</font>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    return text


def load_config(args):
    config = {"input_markdown": "docs/coursework_report_draft.md", "author": None, "cid": None,
        "submission_links": {"code": None, "safe_data": None, "demonstration": None},
        "evidence_files": DEFAULT_EVIDENCE}
    if args.evidence_config:
        supplied = json.loads(local_path(args.evidence_config).read_text(encoding="utf-8-sig"))
        if not isinstance(supplied, dict) or set(supplied) - CONFIG_KEYS:
            raise ValueError("Unsupported build-config fields")
        config.update(supplied)
    if args.input:
        config["input_markdown"] = args.input
    for key in ("author", "cid"):
        if config[key] is not None and (not isinstance(config[key], str) or len(config[key]) > 150):
            raise ValueError("Author/CID must be a short string or null")
    if (not isinstance(config["submission_links"], dict) or
            set(config["submission_links"]) - {"code", "safe_data", "demonstration"}):
        raise ValueError("Only code/safe_data/demonstration link metadata is supported")
    for value in config["submission_links"].values():
        if value is not None and (not isinstance(value, str) or len(value) > 1000):
            raise ValueError("Submission links must be bounded strings or null")
    evidence = config["evidence_files"]
    if not isinstance(evidence, dict) or len(evidence) > 20 or any(not isinstance(v, str) for v in evidence.values()):
        raise ValueError("Evidence files must be a bounded local-path dictionary")
    return config


def split_source(source):
    matches = list(re.finditer(r"^## ([1-6])\. (.+)$", source, flags=re.M))
    if [int(match[1]) for match in matches] != list(range(1, 7)):
        raise ValueError("Expected exactly six numbered English main sections")
    reference = re.search(r"^## References and reproducibility evidence\s*$", source, flags=re.M)
    if reference is None or reference.start() < matches[-1].start():
        raise ValueError("Separate English references section required")
    sections = []
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index < 5 else reference.start()
        sections.append((match[2], source[match.end():end].strip()))
    end = re.search(r"^## 中文", source[reference.end():], flags=re.M)
    references = source[reference.end():reference.end() + end.start()] if end else source[reference.end():]
    return sections, references.strip()


def find_renderer(explicit=None):
    if explicit:
        path = local_path(explicit)
        if not path.is_file():
            raise ValueError("Explicit Poppler renderer missing")
        return path
    available = shutil.which("pdftoppm")
    bundled = Path(sys.executable).resolve().parents[1] / "native/poppler/Library/bin/pdftoppm.exe"
    if available:
        return Path(available)
    if bundled.is_file():
        return bundled
    raise ValueError("Poppler pdftoppm is required; provide --renderer")


def build_report(config, folder, renderer, dpi):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (BaseDocTemplate, Flowable, Frame, PageBreak,
        PageTemplate, Paragraph, Spacer, Table, TableStyle)
    from pypdf import PdfReader

    source_path = local_path(config["input_markdown"])
    source_hash = sha(source_path)
    source = source_path.read_text(encoding="utf-8")
    sections, references = split_source(source)
    fonts = {"FBRegular": Path("C:/Windows/Fonts/arial.ttf"), "FBBold": Path("C:/Windows/Fonts/arialbd.ttf"),
             "FBItalic": Path("C:/Windows/Fonts/ariali.ttf"), "FBBoldItalic": Path("C:/Windows/Fonts/arialbi.ttf")}
    fallback = Path(__import__("reportlab").__file__).resolve().parent / "fonts"
    for name, path in fonts.items():
        if not path.exists():
            path = fallback / {"FBRegular": "Vera.ttf", "FBBold": "VeraBd.ttf", "FBItalic": "VeraIt.ttf", "FBBoldItalic": "VeraBI.ttf"}[name]
            fonts[name] = path
        pdfmetrics.registerFont(TTFont(name, str(path)))
    pdfmetrics.registerFontFamily("FBRegular", normal="FBRegular", bold="FBBold", italic="FBItalic", boldItalic="FBBoldItalic")
    ink, teal, muted = colors.HexColor("#183943"), colors.HexColor("#176B77"), colors.HexColor("#52616A")
    red = colors.HexColor("#9F2E30")
    styles = {
        "body": ParagraphStyle("body", fontName="FBRegular", fontSize=10.3, leading=13.6, spaceAfter=8, textColor=ink),
        "reference": ParagraphStyle("reference", fontName="FBRegular", fontSize=10.3, leading=13.6, spaceAfter=5, textColor=ink),
        "table": ParagraphStyle("table", fontName="FBRegular", fontSize=10, leading=12.2, textColor=ink),
        "tablehead": ParagraphStyle("tablehead", fontName="FBBold", fontSize=10, leading=12.2, textColor=ink),
        "heading": ParagraphStyle("heading", fontName="FBBold", fontSize=17, leading=20, spaceAfter=15, textColor=ink),
        "title": ParagraphStyle("title", fontName="FBBold", fontSize=26, leading=31, spaceAfter=18, textColor=ink),
        "cover": ParagraphStyle("cover", fontName="FBRegular", fontSize=12, leading=17, spaceAfter=13, textColor=ink),
        "callout": ParagraphStyle("callout", fontName="FBRegular", fontSize=10.3, leading=13.6, spaceAfter=9,
            backColor=colors.HexColor("#FFF6E6"), borderPadding=7, borderWidth=.5, borderColor=colors.HexColor("#D7B875"), textColor=ink),
    }
    width, height = A4
    margin = 17 * mm
    content_width = width - 2 * margin
    pdf_path = folder / "focusbuddy_coursework_DRAFT.pdf"

    class Architecture(Flowable):
        def __init__(self):
            super().__init__()
            self.width, self.height = content_width, 111

        def draw(self):
            canvas = self.canv
            box_width = (self.width - 36) / 3
            rows = [
                [("ESP32-S3 video", "Shared source frames"), ("YOLO / Pose / ROI", "Local visual evidence"), ("Host fusion and policy", "Five-second UTC windows")],
                [("PC / Browser / Phone", "Heterogeneous sources"), ("Local timestamped logs", "Source and freshness"), ("Feedback", "Host sound / Loopy link")],
            ]
            for row_index, boxes in enumerate(rows):
                y = 65 - row_index * 54
                for index, lines in enumerate(boxes):
                    x = index * (box_width + 18)
                    canvas.setFillColor(colors.HexColor("#EEF5F5"))
                    canvas.setStrokeColor(teal)
                    canvas.roundRect(x, y, box_width, 42, 4, stroke=1, fill=1)
                    canvas.setFillColor(ink)
                    canvas.setFont("FBBold", 10)
                    canvas.drawCentredString(x + box_width / 2, y + 25, lines[0])
                    canvas.setFont("FBRegular", 10)
                    canvas.drawCentredString(x + box_width / 2, y + 11, lines[1])
                    if index < 2 and (row_index == 0 or index == 0):
                        ax = x + box_width + 3
                        canvas.line(ax, y + 21, ax + 12, y + 21)
                        canvas.line(ax + 12, y + 21, ax + 8, y + 24)
                        canvas.line(ax + 12, y + 21, ax + 8, y + 18)

            x = 2 * (box_width + 18) + box_width / 2
            canvas.line(x, 65, x, 53)
            canvas.line(x, 53, x - 3, 57)
            canvas.line(x, 53, x + 3, 57)
            canvas.line(box_width * 1.5 + 31, 53, 2 * (box_width + 18) + 2, 65)

    class ReplayTimeline(Flowable):
        def __init__(self):
            super().__init__()
            self.width, self.height = content_width, 113

        def draw(self):
            canvas = self.canv
            axis_left, axis_right = 104, self.width - 20
            start, end = -16, 59

            def x(seconds):
                return axis_left + (seconds - start) * (axis_right - axis_left) / (end - start)

            bands = {"Work-related": 74, "Possibly unrelated": 51, "Insufficient evidence": 28}
            for label, y in bands.items():
                canvas.setFont("FBRegular", 10)
                canvas.setFillColor(ink)
                canvas.drawString(0, y - 3, label)
                canvas.setStrokeColor(colors.HexColor("#D5E0E2"))
                canvas.line(axis_left, y, axis_right, y)
            # End times and statuses from the sixteen decoded replay windows [E5].
            times = [value - .166 for value in range(-15, 56, 5)] + [56.834]
            levels = [74] * 4 + [51] * 6 + [28] * 2 + [74] * 3 + [28]
            canvas.setFillColor(teal)
            for seconds, y in zip(times, levels, strict=True):
                canvas.circle(x(seconds), y, 3, fill=1, stroke=0)
            canvas.setFont("FBRegular", 10)
            for count, seconds in enumerate(times[4:10], 1):
                canvas.drawCentredString(x(seconds), 59, str(count))
            canvas.setFillColor(red)
            canvas.circle(x(14.834), 51, 4.5, fill=1, stroke=0)
            canvas.setStrokeColor(red)
            canvas.line(x(14.834), 72, x(14.834), 91)
            canvas.setFont("FBBold", 10)
            canvas.drawString(x(14.834) + 5, 92, "Alert flag +14.834 s")
            canvas.setStrokeColor(muted)
            canvas.setFillColor(ink)
            canvas.setFont("FBRegular", 10)
            for tick in (-15, 0, 15, 30, 45):
                canvas.line(x(tick), 12, x(tick), 16)
                canvas.drawCentredString(x(tick), 1, str(tick))
            canvas.drawRightString(self.width - 2, 1, "Seconds")

    def chrome(canvas, doc):
        canvas.saveState()
        canvas.setFont("FBBold", 10)
        canvas.setFillColor(red)
        canvas.drawString(margin, height - 23, "DRAFT / NOT SUBMISSION READY")
        canvas.setStrokeColor(colors.HexColor("#CDDBDF"))
        canvas.line(margin, height - 30, width - margin, height - 30)
        canvas.setFillColor(muted)
        canvas.setFont("FBRegular", 10)
        label = "Cover" if doc.page == 1 else (f"Main text {doc.page - 1} / 6" if doc.page <= 7 else f"References {doc.page - 7}")
        canvas.drawString(margin, 23, "FocusBuddy | " + label)
        canvas.drawRightString(width - margin, 23, "Evidence draft - 10 December 2026")
        canvas.restoreState()

    doc = BaseDocTemplate(str(pdf_path), pagesize=A4, leftMargin=margin, rightMargin=margin,
        topMargin=43, bottomMargin=42, title="FocusBuddy - DRAFT / NOT SUBMISSION READY", author=config["author"] or "Author not provided")
    doc.addPageTemplates(PageTemplate(id="draft", frames=[Frame(margin, 42, content_width, height - 85,
        leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=chrome))

    def blocks(text, section):
        result, lines = [], text.splitlines()
        index = 0
        while index < len(lines):
            line = lines[index].strip()
            if not line:
                index += 1
                continue
            if line.startswith("|"):
                rows = []
                while index < len(lines) and lines[index].strip().startswith("|"):
                    cells = [cell.strip() for cell in lines[index].strip().strip("|").split("|")]
                    if not all(re.fullmatch(r":?-+:?", cell.replace(" ", "")) for cell in cells):
                        rows.append(cells)
                    index += 1
                count = len(rows[0])
                if any(len(row) != count for row in rows):
                    raise ValueError("Markdown table width is inconsistent")
                proportions = ([.18, .12, .18, .25, .27] if count == 5 else
                    ([.12, .57, .31] if section == 4 else ([.24, .35, .41] if section == 5 else [.13, .58, .29])))
                if count != len(proportions):
                    proportions = [1 / count] * count
                table = Table([[Paragraph(inline(cell), styles["tablehead" if r == 0 else "table"])
                    for cell in row] for r, row in enumerate(rows)], colWidths=[content_width * p for p in proportions], repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E5F0F1")),
                    ("LINEBELOW", (0, 0), (-1, 0), .6, teal), ("LINEBELOW", (0, 1), (-1, -1), .3, colors.HexColor("#D5E0E2")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 5 if section == 7 else 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5 if section == 7 else 6)]))
                result.extend([table, Spacer(1, 9)])
                continue
            paragraph = [line]
            index += 1
            while (index < len(lines) and lines[index].strip() and not lines[index].strip().startswith("|")
                    and not re.match(r"^\d+\.\s", lines[index].strip())):
                paragraph.append(lines[index].strip())
                index += 1
            paragraph = " ".join(paragraph)
            if paragraph.startswith("**Figure 1, system architecture."):
                result.extend([Architecture(), Paragraph(inline(paragraph), styles["body"])])
            elif paragraph.startswith("**Figure 2, replay timeline."):
                result.extend([ReplayTimeline(), Paragraph(inline(paragraph), styles["body"])])
            else:
                warning = paragraph.startswith(("**Data still required:", "**Implementation versus validation:", "**New evidence table", "**Required integrated case"))
                body_style = "reference" if section == 7 else "body"
                result.append(Paragraph(inline(paragraph), styles["callout" if warning else body_style]))
        return result

    story = [Spacer(1, 46), Paragraph("FocusBuddy and Loopy", styles["title"]),
        Paragraph("Context-Aware Desk-Work Sensing and Feedback", styles["title"]),
        Paragraph("DESE71003 Sensing and Internet of Things | Coursework", styles["cover"]), Spacer(1, 17),
        Paragraph("<b>DRAFT / NOT SUBMISSION READY</b><br/>Missing results and delivery metadata are deliberately visible. No 80% cross-environment claim is established.", styles["callout"])]
    for label, value in (("Author", config["author"]), ("CID", config["cid"]),
            ("Deadline", "10 December 2026, 16:00 Europe/London")):
        story.append(Paragraph(f"<b>{label}:</b> {inline(value or 'NOT PROVIDED')}", styles["cover"]))
    for label in ("code", "safe_data", "demonstration"):
        value = config["submission_links"].get(label)
        story.append(Paragraph(f"<b>{label.replace('_', ' ').title()} access:</b> {inline(value or 'NOT PROVIDED / NOT VERIFIED')}", styles["cover"]))
    story.append(Paragraph("Six main-text pages follow. References and evidence locations are separate. Private images and activity text are not included. Local evidence paths do not establish assessor access.", styles["cover"]))
    for index, (title, body) in enumerate(sections, 1):
        story.extend([PageBreak(), Paragraph(f"{index}. {inline(title)}", styles["heading"])])
        story.extend(blocks(body, index))
    story.extend([PageBreak(), Paragraph("References and reproducibility evidence", styles["heading"])])
    story.extend(blocks(references, 7))
    doc.build(story)
    reader = PdfReader(str(pdf_path))
    text_pages = [page.extract_text() or "" for page in reader.pages]
    heading_pages = []
    for index, (title, _) in enumerate(sections, 1):
        phrase = f"{index}. {ascii_punctuation(title)}"
        found = [number + 1 for number, text in enumerate(text_pages) if phrase in text]
        if len(found) != 1:
            raise ValueError(f"Could not validate main heading placement: section {index}")
        heading_pages.append(found[0])
    reference_pages = [number + 1 for number, text in enumerate(text_pages) if "References and reproducibility evidence" in text]
    if heading_pages != list(range(2, 8)) or not reference_pages or reference_pages[0] != 8:
        raise ValueError("Main text exceeds the six-page allocation; edit content/layout, never reduce text below 10 pt")
    if any("DRAFT / NOT SUBMISSION READY" not in text for text in text_pages):
        raise ValueError("Draft marking missing from a page")
    if sha(source_path) != source_hash:
        raise ValueError("Markdown changed during build; rebuild from stable input")
    rendering = folder / "rendered_pages"
    rendering.mkdir()
    completed = subprocess.run([str(renderer), "-r", str(dpi), "-png", str(pdf_path), str(rendering / "page")],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60, check=False)
    if completed.returncode:
        raise ValueError("Poppler rendering failed")
    images = sorted(rendering.glob("page-*.png"))
    if len(images) != len(reader.pages):
        raise ValueError("Not every PDF page was rendered")
    import pdfplumber
    minimum_sizes = []
    outside = []
    with pdfplumber.open(str(pdf_path)) as checked:
        for number, page in enumerate(checked.pages, 1):
            minimum_sizes.append(round(min(char["size"] for char in page.chars), 3))
            for char in page.chars:
                if char["x0"] < -1 or char["x1"] > page.width + 1 or char["top"] < -1 or char["bottom"] > page.height + 1:
                    outside.append(number)
    if min(minimum_sizes) < 9.99 or outside:
        raise ValueError("PDF text size or page-boundary verification failed")
    evidence = []
    for label, path in config["evidence_files"].items():
        item = local_path(path)
        evidence.append({"id": label, "path": path, "exists": item.is_file(), "sha256": sha(item) if item.is_file() else None})
    manifest = {"schema_version": "coursework_draft_build_v1", "status": "DRAFT_NOT_SUBMISSION_READY",
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "input_markdown": config["input_markdown"], "input_sha256": source_hash,
        "pdf": pdf_path.name, "pdf_sha256": sha(pdf_path), "total_pages": len(reader.pages), "cover_pages": 1,
        "main_text_pages": 6, "main_heading_pages": heading_pages, "references_start_page": 8,
        "minimum_text_font_size_pt_by_page": minimum_sizes, "main_text_minimum_font_size_pt": min(minimum_sizes[1:7]),
        "page_boundary_check": "passed", "draft_mark_each_page": True, "render_dpi": dpi,
        "rendered_pages": [{"file": image.relative_to(folder).as_posix(), "sha256": sha(image)} for image in images],
        "visual_review": "PENDING_MANUAL_INSPECTION_OF_EVERY_RENDERED_PAGE",
        "source_transformations": ["English numbered sections only; Chinese editorial list excluded",
            "punctuation normalised to ASCII dashes", "vector figures for architecture and annotated replay",
            "main sections use one page each; no font smaller than 10 pt", "cover values supplied only by explicit local config"],
        "evidence_files": evidence, "network_calls": 0, "camera_opened": False, "training_started": False,
        "missing_fields": [key for key in ("author", "cid") if not config[key]] +
            ["submission_links." + key for key in ("code", "safe_data", "demonstration") if not config["submission_links"].get(key)],
        "readiness": {"new_synchronized_case": "NOT_ESTABLISHED_BY_THIS_BUILD", "new_ABC_results": "NOT_ESTABLISHED_BY_THIS_BUILD",
            "cross_environment_80_percent": "NOT_ESTABLISHED", "external_link_access": "NOT_CHECKED"}}
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", help="English report Markdown; overrides the local config")
    parser.add_argument("--evidence-config", help="Optional JSON with input_markdown, author, cid, submission_links, evidence_files")
    parser.add_argument("--output-parent", default="data/Camera/comparison_exports")
    parser.add_argument("--renderer", help="Explicit local Poppler pdftoppm path")
    parser.add_argument("--dpi", type=int, default=110)
    args = parser.parse_args(argv)
    if not 96 <= args.dpi <= 200:
        parser.error("Use 96-200 DPI for readable page inspection")
    config = load_config(args)
    renderer = find_renderer(args.renderer)
    folder = local_path(args.output_parent) / ("coursework_draft_" + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=False)
    saved_config = {**config, "author": None, "cid": None}
    (folder / "build_config.json").write_text(json.dumps(saved_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = build_report(config, folder, renderer, args.dpi)
    (folder / "build_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"directory": str(folder), "pdf": manifest["pdf"], "pages": manifest["total_pages"],
        "main_text_pages": manifest["main_text_pages"], "minimum_main_font_pt": manifest["main_text_minimum_font_size_pt"],
        "status": manifest["status"], "visual_review": manifest["visual_review"]}, ensure_ascii=False))
    return folder


if __name__ == "__main__":
    main()
