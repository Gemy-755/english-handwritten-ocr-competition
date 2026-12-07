"""Unit tests for pure-Python metrics, table parsing, HTML conversion, and label masking."""

import json
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.metrics import (
    compute_cer,
    compute_latex_exact_match,
    compute_table_cell_f1,
    compute_wer,
    markdown_table_to_json,
    parse_markdown_table,
)


class TestMetricsAndTables(unittest.TestCase):
    def test_cer_and_wer_exact(self) -> None:
        self.assertEqual(compute_cer(["hello world"], ["hello world"]), 0.0)
        self.assertEqual(compute_wer(["hello world"], ["hello world"]), 0.0)

    def test_cer_and_wer_edits(self) -> None:
        # "cat" -> "bat" is 1 char edit out of 3, 1 word edit out of 1
        self.assertAlmostEqual(compute_cer(["bat"], ["cat"]), 1.0 / 3.0)
        self.assertAlmostEqual(compute_wer(["bat"], ["cat"]), 1.0)

    def test_cer_and_wer_strip_punctuation(self) -> None:
        self.assertEqual(
            compute_cer(["Hello, world!"], ["Hello world"], strip_punctuation=True), 0.0
        )
        self.assertEqual(
            compute_wer(["Hello, world!"], ["Hello world"], strip_punctuation=True), 0.0
        )

    def test_latex_normalized_match(self) -> None:
        preds = ["$ \\frac{a}{b} = c $"]
        refs = [r"\frac{a}{b}=c"]
        self.assertEqual(compute_latex_exact_match(preds, refs), 1.0)

    def test_markdown_table_parse_and_json(self) -> None:
        md = (
            "| Model | CER (%) |\n"
            "| --- | --- |\n"
            "| TrOCR | 6.50 |\n"
            "| Qwen2-VL | 3.20 |"
        )
        rows = parse_markdown_table(md)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1], ["TrOCR", "6.50"])

        parsed_json = json.loads(markdown_table_to_json(md))
        self.assertEqual(len(parsed_json), 2)
        self.assertEqual(parsed_json[1]["Model"], "Qwen2-VL")
        self.assertEqual(parsed_json[1]["CER (%)"], "3.20")

    def test_table_cell_f1(self) -> None:
        md_ref = "| A | B |\n| --- | --- |\n| 1 | 2 |"
        md_pred = "| A | B |\n| --- | --- |\n| 1 | 3 |"
        # 3 out of 4 cells match -> precision=3/4, recall=3/4, F1=0.75
        self.assertAlmostEqual(compute_table_cell_f1([md_pred], [md_ref]), 0.75)


if __name__ == "__main__":
    unittest.main()
