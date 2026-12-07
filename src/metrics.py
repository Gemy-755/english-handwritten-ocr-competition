"""Evaluation metrics for English Handwritten OCR, Math Equations, and Table Extraction.

Implements:
- Character Error Rate (CER)
- Word Error Rate (WER)
- Normalized LaTeX Equation Exact Match
- Markdown Table Parsing -> JSON Conversion & Cell-Level F1
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Sequence, Tuple


def _levenshtein(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute Levenshtein edit distance between two sequences using O(min(N,M)) space."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, tok_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, tok_b in enumerate(seq_b, start=1):
            cost = 0 if tok_a == tok_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalize_text(
    text: str,
    lowercase: bool = False,
    strip_punctuation: bool = False,
) -> str:
    """Collapse redundant whitespace and optionally lowercase or strip punctuation."""
    cleaned = text or ""
    if strip_punctuation:
        cleaned = re.sub(r"[.,;:!?\"'`~()\[\]{}\-—–]", "", cleaned)
    cleaned = " ".join(cleaned.strip().split())
    return cleaned.lower() if lowercase else cleaned


def compute_cer(
    predictions: Sequence[str],
    references: Sequence[str],
    lowercase: bool = False,
    strip_punctuation: bool = False,
) -> float:
    """Compute corpus-level Character Error Rate (total char edits / total reference chars)."""
    total_edits = 0
    total_chars = 0
    for pred, ref in zip(predictions, references):
        p = list(normalize_text(pred, lowercase=lowercase, strip_punctuation=strip_punctuation))
        r = list(normalize_text(ref, lowercase=lowercase, strip_punctuation=strip_punctuation))
        total_edits += _levenshtein(p, r)
        total_chars += len(r)
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_chars


def compute_wer(
    predictions: Sequence[str],
    references: Sequence[str],
    lowercase: bool = False,
    strip_punctuation: bool = False,
) -> float:
    """Compute corpus-level Word Error Rate (total word edits / total reference words)."""
    total_edits = 0
    total_words = 0
    for pred, ref in zip(predictions, references):
        p = normalize_text(pred, lowercase=lowercase, strip_punctuation=strip_punctuation).split()
        r = normalize_text(ref, lowercase=lowercase, strip_punctuation=strip_punctuation).split()
        total_edits += _levenshtein(p, r)
        total_words += len(r)
    if total_words == 0:
        return 0.0 if total_edits == 0 else 1.0
    return total_edits / total_words


def normalize_latex(expr: str) -> str:
    """Strip outer math delimiters and whitespace for fair LaTeX comparison."""
    s = (expr or "").strip()
    s = re.sub(r"^\$\$|\$\$$", "", s).strip()
    s = re.sub(r"^\$|\$$", "", s).strip()
    s = re.sub(r"\s+", "", s)
    return s


def compute_latex_exact_match(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Return fraction of math equations matching after LaTeX whitespace normalization."""
    if not references:
        return 0.0
    matches = sum(
        1 for p, r in zip(predictions, references) if normalize_latex(p) == normalize_latex(r)
    )
    return matches / len(references)


def parse_markdown_table(md_text: str) -> List[List[str]]:
    """Parse a Markdown table string into a 2D list of stripped cell strings."""
    rows: List[List[str]] = []
    for raw_line in (md_text or "").splitlines():
        line = raw_line.strip()
        if not line or "|" not in line:
            continue
        # Strip leading/trailing pipe and split cells
        inner = line.strip("|")
        cells = [c.strip() for c in inner.split("|")]
        # Skip markdown separator rows such as | --- | :---: |
        if cells and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells if c != ""):
            continue
        if cells:
            rows.append(cells)
    return rows


def markdown_table_to_json(md_text: str) -> str:
    """Convert the first Markdown table in `md_text` into a structured JSON string."""
    rows = parse_markdown_table(md_text)
    if len(rows) < 2:
        return json.dumps({"rows": rows}, indent=2, ensure_ascii=False)

    headers = rows[0]
    records: List[Dict[str, str]] = []
    for row in rows[1:]:
        record = {}
        for idx, col_name in enumerate(headers):
            key = col_name or f"col_{idx + 1}"
            record[key] = row[idx] if idx < len(row) else ""
        records.append(record)
    return json.dumps(records, indent=2, ensure_ascii=False)


def compute_table_cell_f1(predictions: Sequence[str], references: Sequence[str]) -> float:
    """Compute position-aware cell F1 across predicted and reference Markdown tables."""
    if not references:
        return 0.0
    f1_scores: List[float] = []
    for pred, ref in zip(predictions, references):
        p_rows = parse_markdown_table(pred)
        r_rows = parse_markdown_table(ref)
        p_cells = {(r, c, normalize_text(val, True)) for r, row in enumerate(p_rows) for c, val in enumerate(row)}
        r_cells = {(r, c, normalize_text(val, True)) for r, row in enumerate(r_rows) for c, val in enumerate(row)}
        if not p_cells and not r_cells:
            f1_scores.append(1.0)
            continue
        if not p_cells or not r_cells:
            f1_scores.append(0.0)
            continue
        tp = len(p_cells & r_cells)
        precision = tp / len(p_cells)
        recall = tp / len(r_cells)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores)


def evaluate_ocr_predictions(
    predictions: Sequence[str],
    references: Sequence[str],
) -> Dict[str, float]:
    """Return strict, case-insensitive, and punctuation-free CER and WER scores."""
    return {
        "cer": compute_cer(predictions, references, lowercase=False),
        "wer": compute_wer(predictions, references, lowercase=False),
        "cer_uncased": compute_cer(predictions, references, lowercase=True),
        "wer_uncased": compute_wer(predictions, references, lowercase=True),
        "cer_no_punct": compute_cer(predictions, references, lowercase=True, strip_punctuation=True),
        "wer_no_punct": compute_wer(predictions, references, lowercase=True, strip_punctuation=True),
    }
