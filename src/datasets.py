"""Multi-task dataset builders and PyTorch collators for English HTR Competition.

Covers four unified capabilities:
1. Single-line English Handwriting (Teklia/IAM-line)
2. Multi-line English Handwritten Essays (stitched real IAM lines + optional equations)
3. Handwritten Mathematical Equations -> LaTeX
4. Bonus Table Extraction -> Markdown tables (PubTabNet stream + handwritten-style grids)
"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import io
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils.data import Dataset

from src.augmentation import HandwritingAugmentor
from src.preprocessing import DocumentPreprocessor


DEFAULT_PROMPTS: Dict[str, str] = {
    "auto": (
        "Transcribe all handwritten English text in this image accurately line by line. "
        "If there are mathematical equations, format them cleanly in LaTeX enclosed in $...$ or $$...$$. "
        "If there is a table, extract its full structure and values as a clean Markdown table. "
        "Output only the recognized content without extra commentary."
    ),
    "essay": (
        "Transcribe the entire handwritten English text in this image accurately, "
        "preserving line breaks and punctuation. Format any inline mathematical expressions "
        "in LaTeX ($...$). Output only the transcription."
    ),
    "math": (
        "Transcribe the handwritten mathematical equation in this image into valid LaTeX. "
        "Output only the LaTeX expression."
    ),
    "table": (
        "Extract all rows, headers, and cell values from the table in this image as a clean "
        "Markdown table. Output only the Markdown table."
    ),
}


@dataclass
class HTRSample:
    """Unified in-memory sample representation across all tasks."""

    image: Image.Image
    text: str
    task: str  # "line" | "essay" | "math" | "table"
    prompt: str


class _HTMLTableParser(HTMLParser):
    """Lightweight HTML table parser converting PubTabNet HTML into 2D string rows."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: List[List[str]] = []
        self._current_row: Optional[List[str]] = None
        self._in_cell = False
        self._cell_buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._current_row = []
        elif tag in ("td", "th") and self._current_row is not None:
            self._in_cell = True
            self._cell_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("td", "th") and self._in_cell and self._current_row is not None:
            cell_text = " ".join("".join(self._cell_buf).split()).replace("|", "/")
            self._current_row.append(cell_text)
            self._in_cell = False
            self._cell_buf = []
        elif tag == "tr" and self._current_row is not None:
            if any(cell != "" for cell in self._current_row):
                self.rows.append(self._current_row)
            self._current_row = None

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_buf.append(data)


def html_table_to_markdown(html_str: str) -> str:
    """Convert an HTML table string into a normalized GitHub-Flavored Markdown table."""
    parser = _HTMLTableParser()
    parser.feed(html_str)
    rows = parser.rows
    if not rows:
        return ""

    num_cols = max(len(r) for r in rows)
    if num_cols == 0:
        return ""

    padded = [r + [""] * (num_cols - len(r)) for r in rows]
    header = padded[0]
    sep = ["---"] * num_cols

    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _extract_image(raw_img: Any) -> Optional[Image.Image]:
    """Convert PIL, bytes, or dict-wrapped image objects into an RGB PIL Image."""
    if raw_img is None:
        return None
    if isinstance(raw_img, Image.Image):
        return raw_img.convert("RGB")
    if isinstance(raw_img, dict) and "bytes" in raw_img and raw_img["bytes"] is not None:
        return Image.open(io.BytesIO(raw_img["bytes"])).convert("RGB")
    if isinstance(raw_img, (bytes, bytearray)):
        return Image.open(io.BytesIO(raw_img)).convert("RGB")
    if isinstance(raw_img, np.ndarray):
        return Image.fromarray(raw_img).convert("RGB")
    return None


def _pick_first_present(row: Dict[str, Any], candidates: Sequence[str]) -> Any:
    for key in candidates:
        if key in row and row[key] is not None:
            return row[key]
    return None


def load_iam_line_samples(
    dataset_name: str = "Teklia/IAM-line",
    split: str = "train",
    max_samples: Optional[int] = None,
    prompt: str = DEFAULT_PROMPTS["essay"],
) -> List[HTRSample]:
    """Load English handwritten line samples from Hugging Face."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    if max_samples is not None and max_samples < len(ds):
        ds = ds.select(range(max_samples))

    samples: List[HTRSample] = []
    for row in ds:
        img = _extract_image(_pick_first_present(row, ("image", "img")))
        txt = _pick_first_present(row, ("text", "transcription", "label"))
        if img is None or not txt or not str(txt).strip():
            continue
        samples.append(
            HTRSample(image=img, text=" ".join(str(txt).split()), task="line", prompt=prompt)
        )
    return samples


def build_synthetic_math_samples(
    num_samples: int = 200,
    seed: int = 42,
    prompt: str = DEFAULT_PROMPTS["math"],
) -> List[HTRSample]:
    """Generate clean rendered mathematical formula images paired with LaTeX strings."""
    import matplotlib.pyplot as plt

    formulas = [
        r"y = m x + b",
        r"E = m c^2",
        r"a^2 + b^2 = c^2",
        r"x = \frac{-b \pm \sqrt{b^2 - 4 a c}}{2 a}",
        r"f(x) = \int_{0}^{1} x^2 \, dx = \frac{1}{3}",
        r"\sum_{i=1}^{n} i = \frac{n(n+1)}{2}",
        r"\sigma(z) = \frac{1}{1 + e^{-z}}",
        r"\mathcal{L} = -\sum_{i} y_i \log(\hat{y}_i)",
        r"\nabla_{\theta} J(\theta) = \frac{1}{m} X^T (X\theta - y)",
        r"\lim_{x \to 0} \frac{\sin x}{x} = 1",
    ]
    rng = random.Random(seed)
    samples: List[HTRSample] = []
    for _ in range(num_samples):
        expr = rng.choice(formulas)
        fig = plt.figure(figsize=(4.5, 1.2), dpi=140)
        fig.patch.set_facecolor("white")
        plt.text(0.5, 0.5, f"${expr}$", fontsize=18, ha="center", va="center", color="black")
        plt.axis("off")
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.15, facecolor="white")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        samples.append(HTRSample(image=img, text=expr, task="math", prompt=prompt))
    return samples


def load_math_samples(
    dataset_name: str = "linxy/LaTeX_OCR",
    fallback_dataset: str = "deepcopy/MathWriting-human",
    split: str = "train",
    max_samples: Optional[int] = 1000,
    prompt: str = DEFAULT_PROMPTS["math"],
    dataset_config: Optional[str] = "human_handwrite",
) -> List[HTRSample]:
    """Load handwritten math expression -> LaTeX pairs with robust fallback support."""
    from datasets import load_dataset

    candidates: List[Tuple[str, Optional[str]]] = [
        (dataset_name, dataset_config),
        ("linxy/LaTeX_OCR", "synthetic_handwrite"),
        (fallback_dataset, None),
    ]

    for cand_name, cand_cfg in candidates:
        try:
            kwargs: Dict[str, Any] = {"split": split, "streaming": True}
            if cand_cfg:
                kwargs["name"] = cand_cfg
            ds = load_dataset(cand_name, **kwargs)
            samples: List[HTRSample] = []
            for row in ds:
                img = _extract_image(_pick_first_present(row, ("image", "img")))
                latex = _pick_first_present(row, ("text", "latex", "formula", "label"))
                if img is None or not latex or not str(latex).strip():
                    continue
                cleaned = " ".join(str(latex).split())
                samples.append(HTRSample(image=img, text=cleaned, task="math", prompt=prompt))
                if max_samples is not None and len(samples) >= max_samples:
                    break
            if samples:
                print(f"[Math] Loaded {len(samples)} samples from {cand_name} ({cand_cfg or 'default'}).")
                return samples
        except Exception as exc:
            print(f"[Math] Warning: failed to load {cand_name} ({cand_cfg}): {exc}")
            continue

    print("[Math] Falling back to synthetic LaTeX equation renderer.")
    return build_synthetic_math_samples(num_samples=min(max_samples or 200, 300), prompt=prompt)


def build_essay_samples(
    line_samples: Sequence[HTRSample],
    math_samples: Sequence[HTRSample] = (),
    num_essays: int = 1000,
    min_lines: int = 3,
    max_lines: int = 6,
    equation_prob: float = 0.30,
    seed: int = 42,
    prompt: str = DEFAULT_PROMPTS["auto"],
) -> List[HTRSample]:
    """Compose realistic multi-line handwritten English essay pages from real IAM lines.

    Optionally embeds a real handwritten math equation mid-essay to match exam scenarios.
    """
    if len(line_samples) < max_lines:
        return []

    rng = random.Random(seed)
    essays: List[HTRSample] = []

    for _ in range(num_essays):
        n_lines = rng.randint(min_lines, max_lines)
        chosen_lines = rng.sample(list(line_samples), n_lines)
        items: List[Tuple[Image.Image, str]] = [(s.image, s.text) for s in chosen_lines]

        if math_samples and rng.random() < equation_prob:
            eq = rng.choice(math_samples)
            insert_idx = rng.randint(1, len(items) - 1)
            eq_text = eq.text if eq.text.startswith("$") else f"${eq.text}$"
            items.insert(insert_idx, (eq.image, eq_text))

        # Normalize widths slightly while preserving aspect ratio
        target_page_w = rng.randint(760, 960)
        pad_x = rng.randint(24, 48)
        line_gap = rng.randint(14, 28)

        resized_items: List[Tuple[Image.Image, str]] = []
        total_h = rng.randint(28, 48)
        for img, txt in items:
            w, h = img.size
            max_w = target_page_w - 2 * pad_x
            if w > max_w or (w < max_w * 0.45 and "\n" not in txt):
                scale = min(max_w / max(w, 1), rng.uniform(0.9, 1.35))
                new_w = max(40, int(w * scale))
                new_h = max(24, int(h * scale))
                img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
            resized_items.append((img, txt))
            total_h += img.size[1] + line_gap

        total_h += 24
        bg_tone = rng.randint(242, 255)
        canvas = Image.new("RGB", (target_page_w, total_h), (bg_tone, bg_tone, bg_tone))
        y_cursor = rng.randint(20, 36)

        for img, _ in resized_items:
            x_offset = pad_x + rng.randint(0, 18)
            if x_offset + img.size[0] > target_page_w - 10:
                x_offset = max(8, target_page_w - img.size[0] - 10)
            canvas.paste(img, (x_offset, y_cursor))
            y_cursor += img.size[1] + line_gap

        full_text = "\n".join(txt for _, txt in resized_items)
        essays.append(HTRSample(image=canvas, text=full_text, task="essay", prompt=prompt))

    return essays


def build_synthetic_table_samples(
    num_tables: int = 400,
    iam_samples: Sequence[HTRSample] = (),
    seed: int = 42,
    prompt: str = DEFAULT_PROMPTS["table"],
) -> List[HTRSample]:
    """Generate exam-style handwritten/grid tables paired with Markdown ground truth.

    Ensures strong bonus-task generalization on hand-drawn or exam tables containing
    numbers, metrics, student scores, and short English phrases.
    """
    rng = random.Random(seed)
    headers_pool = [
        ["Model", "CER (%)", "WER (%)", "Params"],
        ["Subject", "Score", "Grade", "Remarks"],
        ["Epoch", "Train Loss", "Val Loss", "Accuracy"],
        ["Method", "Precision", "Recall", "F1 Score"],
        ["Item", "Quantity", "Unit Price", "Total"],
    ]
    row_words = [
        "Baseline", "TrOCR", "Qwen2-VL", "ResNet", "LSTM", "CNN", "Math", "Physics",
        "Deep Learning", "Pass", "Good", "Excellent", "Alpha", "Beta", "Gamma", "Delta",
    ]
    iam_snippets = [s for s in iam_samples if len(s.text.split()) <= 3] if iam_samples else []

    font = ImageFont.load_default()
    samples: List[HTRSample] = []

    for _ in range(num_tables):
        headers = rng.choice(headers_pool)
        n_cols = len(headers)
        n_rows = rng.randint(2, 4)

        table_rows: List[List[str]] = [headers]
        for r_idx in range(n_rows):
            row: List[str] = []
            for c_idx in range(n_cols):
                if c_idx == 0:
                    val = f"{rng.choice(row_words)} {r_idx + 1}"
                elif "%" in headers[c_idx] or "Loss" in headers[c_idx]:
                    val = f"{rng.uniform(1.2, 18.5):.2f}"
                elif "Score" in headers[c_idx] or "Total" in headers[c_idx]:
                    val = str(rng.randint(55, 99))
                elif "Epoch" in headers[c_idx] or "Quantity" in headers[c_idx]:
                    val = str(rng.randint(1, 20))
                else:
                    val = rng.choice(["A", "B+", "Pass", "1.8M", "2.1B", "0.91", "0.87"])
                row.append(val)
            table_rows.append(row)

        col_w = rng.randint(135, 165)
        row_h = rng.randint(46, 58)
        margin = 24
        width = margin * 2 + col_w * n_cols
        height = margin * 2 + row_h * (len(table_rows))

        bg_val = rng.randint(244, 255)
        img = Image.new("RGB", (width, height), (bg_val, bg_val, bg_val))
        draw = ImageDraw.Draw(img)

        ink = (rng.randint(15, 45), rng.randint(15, 45), rng.randint(25, 65))
        # Draw slightly imperfect grid lines
        for r_idx in range(len(table_rows) + 1):
            y = margin + r_idx * row_h
            jitter0 = rng.randint(-2, 2)
            jitter1 = rng.randint(-2, 2)
            draw.line([(margin, y + jitter0), (width - margin, y + jitter1)], fill=ink, width=2)
        for c_idx in range(n_cols + 1):
            x = margin + c_idx * col_w
            jitter0 = rng.randint(-2, 2)
            jitter1 = rng.randint(-2, 2)
            draw.line([(x + jitter0, margin), (x + jitter1, height - margin)], fill=ink, width=2)

        # Render cell text (occasionally paste a real IAM handwritten word crop in column 0)
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                cx = margin + c_idx * col_w + rng.randint(8, 16)
                cy = margin + r_idx * row_h + rng.randint(12, 18)
                if r_idx > 0 and c_idx == 0 and iam_snippets and rng.random() < 0.35:
                    snip = rng.choice(iam_snippets)
                    crop = snip.image.copy()
                    crop.thumbnail((col_w - 16, row_h - 12), Image.Resampling.BICUBIC)
                    img.paste(crop, (margin + c_idx * col_w + 8, margin + r_idx * row_h + 6))
                    table_rows[r_idx][c_idx] = snip.text
                else:
                    draw.text((cx, cy), val, fill=ink, font=font)

        sep = ["---"] * n_cols
        md_lines = [
            "| " + " | ".join(table_rows[0]) + " |",
            "| " + " | ".join(sep) + " |",
        ] + ["| " + " | ".join(r) + " |" for r in table_rows[1:]]

        samples.append(
            HTRSample(image=img, text="\n".join(md_lines), task="table", prompt=prompt)
        )

    return samples


def load_table_samples(
    dataset_name: str = "apoidea/pubtabnet-html",
    split: str = "train",
    max_samples: int = 800,
    synthetic_ratio: float = 0.5,
    iam_samples: Sequence[HTRSample] = (),
    seed: int = 42,
    prompt: str = DEFAULT_PROMPTS["table"],
) -> List[HTRSample]:
    """Load real PubTabNet table samples (streamed) and mix with synthetic exam tables."""
    target_synth = int(max_samples * synthetic_ratio)
    target_real = max(0, max_samples - target_synth)

    real_samples: List[HTRSample] = []
    if target_real > 0:
        try:
            from datasets import load_dataset

            ds = load_dataset(dataset_name, split=split, streaming=True)
            for row in ds:
                img = _extract_image(_pick_first_present(row, ("image", "img")))
                html_str = _pick_first_present(row, ("html", "gt_table", "text", "label"))
                if img is None or not html_str:
                    continue
                md = html_table_to_markdown(str(html_str))
                if not md:
                    continue
                real_samples.append(HTRSample(image=img, text=md, task="table", prompt=prompt))
                if len(real_samples) >= target_real:
                    break
        except Exception:
            # Fall back smoothly to 100% synthetic tables if streaming fails offline
            target_synth = max_samples

    needed_synth = max_samples - len(real_samples)
    synth_samples = build_synthetic_table_samples(
        num_tables=max(0, needed_synth),
        iam_samples=iam_samples,
        seed=seed,
        prompt=prompt,
    )
    combined = real_samples + synth_samples
    random.Random(seed).shuffle(combined)
    return combined


class TrOCRLineDataset(Dataset):
    """PyTorch Dataset returning pixel_values and padded -100 labels for TrOCR."""

    def __init__(
        self,
        samples: Sequence[HTRSample],
        processor: Any,
        preprocessor: Optional[DocumentPreprocessor] = None,
        augmentor: Optional[HandwritingAugmentor] = None,
        max_target_length: int = 128,
    ) -> None:
        self.samples = list(samples)
        self.processor = processor
        self.preprocessor = preprocessor
        self.augmentor = augmentor
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        image = sample.image.convert("RGB")
        if self.augmentor is not None:
            image = self.augmentor(image)
        if self.preprocessor is not None:
            image = self.preprocessor.process(image, for_vlm=False)

        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            sample.text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        ).input_ids
        pad_id = self.processor.tokenizer.pad_token_id
        labels = [tok if tok != pad_id else -100 for tok in labels]

        return {
            "pixel_values": pixel_values,
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class Qwen2VLMultitaskDataset(Dataset):
    """PyTorch Dataset wrapping multi-task HTR samples for Qwen2-VL SFT."""

    def __init__(
        self,
        samples: Sequence[HTRSample],
        preprocessor: Optional[DocumentPreprocessor] = None,
        augmentor: Optional[HandwritingAugmentor] = None,
    ) -> None:
        self.samples = list(samples)
        self.preprocessor = preprocessor
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image = sample.image.convert("RGB")
        if self.augmentor is not None:
            image = self.augmentor(image)
        if self.preprocessor is not None:
            image = self.preprocessor.process(image, for_vlm=True)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": sample.prompt},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": sample.text}],
            },
        ]
        return {"messages": messages, "image": image, "task": sample.task}


def find_subsequence(sequence: List[int], pattern: List[int]) -> int:
    """Return the first index where `pattern` ends (+1) inside `sequence`, or -1."""
    plen = len(pattern)
    if plen == 0 or len(sequence) < plen:
        return -1
    for i in range(len(sequence) - plen + 1):
        if sequence[i : i + plen] == pattern:
            return i + plen
    return -1


class Qwen2VLDataCollator:
    """Collator for Qwen2-VL with exact assistant-only (-100) loss masking."""

    def __init__(self, processor: Any, max_length: int = 1536) -> None:
        self.processor = processor
        self.max_length = max_length
        tokenizer = processor.tokenizer
        self.pad_id = tokenizer.pad_token_id
        self.image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.assistant_header_ids = tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        )

    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        texts = [
            self.processor.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False
            )
            for ex in examples
        ]
        images = [ex["image"] for ex in examples]

        batch = self.processor(
            text=texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        labels = batch["input_ids"].clone()
        for i in range(labels.size(0)):
            seq = labels[i].tolist()
            ans_start = find_subsequence(seq, self.assistant_header_ids)
            if ans_start > 0:
                labels[i, :ans_start] = -100

        if self.pad_id is not None:
            labels[labels == self.pad_id] = -100
        if self.image_pad_id is not None and self.image_pad_id >= 0:
            labels[labels == self.image_pad_id] = -100

        batch["labels"] = labels
        return batch
