"""PDF report generation.

We hand-build a minimal one-page PDF rather than pulling in a PDF library.
The format is PDF 1.4 with a single Helvetica font, which is enough for a
plain text report and keeps the dependency footprint small.
"""

import textwrap
from datetime import datetime, timezone

from veritas.inference import get_risk_profile


def escape_pdf_text(value: str) -> str:
    safe_value = value.encode("latin-1", "replace").decode("latin-1")
    return safe_value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_simple_pdf(lines: list[str]) -> bytes:
    page_height = 792
    start_x = 50
    start_y = 750
    line_gap = 16

    content_ops = ["BT", "/F1 11 Tf", f"{start_x} {start_y} Td"]
    first_line = True

    for raw_line in lines:
        if not raw_line:
            raw_line = " "
        for wrapped in textwrap.wrap(raw_line, width=92) or [" "]:
            safe_line = escape_pdf_text(wrapped)
            if first_line:
                content_ops.append(f"({safe_line}) Tj")
                first_line = False
            else:
                content_ops.append(f"0 -{line_gap} Td")
                content_ops.append(f"({safe_line}) Tj")

            current_line_index = len([op for op in content_ops if op.endswith("Tj")])
            current_y = start_y - ((current_line_index - 1) * line_gap)
            if current_y <= 60:
                break

        current_line_index = len([op for op in content_ops if op.endswith("Tj")])
        current_y = start_y - ((current_line_index - 1) * line_gap)
        if current_y <= 60:
            break

    content_ops.append("ET")
    content_stream = "\n".join(content_ops).encode("latin-1", "replace")

    objects = []
    objects.append(b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj")
    objects.append(b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj")
    objects.append(
        f"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 {page_height}] "
        f"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >> endobj".encode("latin-1")
    )
    objects.append(
        f"4 0 obj << /Length {len(content_stream)} >> stream\n".encode("latin-1")
        + content_stream
        + b"\nendstream endobj"
    )
    objects.append(b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj")

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)
        pdf.extend(b"\n")

    xref_start = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        (
            f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_start}\n%%EOF"
        ).encode("latin-1")
    )
    return bytes(pdf)


def generate_report_bytes(
    source_text: str,
    result: dict,
    explainability: list[str],
    xai_data: dict,
) -> bytes:
    risk_label, risk_note = get_risk_profile(result["prediction"], result["fake_probability"])
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    influential_summary = ", ".join(item["word"] for item in xai_data.get("influential_words", [])[:6])
    suspicious_summary = ", ".join(xai_data.get("suspicious_words", [])[:6]) or "None detected"

    report_lines = [
        "Fake News Detection Analysis Report",
        f"Generated: {timestamp}",
        "",
        "Prediction Summary",
        f"Classification: {result['label']}",
        f"Confidence Score: {result['confidence']:.2f}%",
        f"Real Probability: {result['real_probability']:.2f}%",
        f"Fake Probability: {result['fake_probability']:.2f}%",
        f"Risk Indicator: {risk_label}",
        f"Risk Note: {risk_note}",
        "",
        "Input Text Preview",
        source_text,
        "",
        "Explainability Notes",
    ]
    report_lines.extend(f"- {item}" for item in explainability)
    report_lines.extend(
        [
            "",
            "Explainable AI Summary",
            f"- Explanation Card: {xai_data.get('explanation', {}).get('details', '')}",
            f"- Most Influential Words: {influential_summary or 'Not available'}",
            f"- Suspicious Words: {suspicious_summary}",
            "",
            "Model Information",
            "- Backbone: DistilBERT",
            "- Framework: PyTorch + Hugging Face Transformers",
            "- Inference Path: Tokenizer -> DistilBERT -> Classification Layer -> Prediction",
        ]
    )
    return build_simple_pdf(report_lines)
