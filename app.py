"""Interactive Gradio Web App for Live Practical Exam Evaluation.

Upload or snap a photo of a handwritten English essay (with optional math
equations or tables), inspect the preprocessed image, view extracted text/JSON,
and optionally compute live CER & WER against a reference answer.
"""

from __future__ import annotations

from pathlib import Path
import gradio as gr
import yaml

from src.datasets import DEFAULT_PROMPTS
from src.inference import Qwen2VLHTRPredictor
from src.metrics import compute_cer, compute_wer
from src.preprocessing import PreprocessConfig


CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "project_config.yaml"
_PREDICTOR: Qwen2VLHTRPredictor | None = None


def get_predictor() -> Qwen2VLHTRPredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        adapter_dir = Path(cfg["qwen2_vl"]["output_dir"]) / "best_adapter"
        _PREDICTOR = Qwen2VLHTRPredictor(
            base_model_id=cfg["qwen2_vl"]["model_id"],
            adapter_path=str(adapter_dir) if adapter_dir.exists() else None,
            prep_config=PreprocessConfig(**cfg["preprocessing"]),
            prompts=cfg.get("prompts", DEFAULT_PROMPTS),
        )
    return _PREDICTOR


def run_ocr(
    image,
    mode: str,
    apply_preprocess: bool,
    ignore_punctuation: bool,
    reference_text: str,
):
    if image is None:
        return None, "Please upload an image.", "", "N/A"
    predictor = get_predictor()
    res = predictor.predict(image, mode=mode, apply_preprocess=apply_preprocess)

    metrics_str = "Provide a Reference Answer above to compute live CER / WER."
    if reference_text and reference_text.strip():
        cer = compute_cer(
            [res["text"]], [reference_text], strip_punctuation=ignore_punctuation
        ) * 100.0
        wer = compute_wer(
            [res["text"]], [reference_text], strip_punctuation=ignore_punctuation
        ) * 100.0
        tag = " (No Punctuation)" if ignore_punctuation else ""
        metrics_str = f"CER{tag}: {cer:.2f}%  |  WER{tag}: {wer:.2f}%"

    return res["preprocessed_image"], res["text"], res["table_json"], metrics_str


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="English Handwritten OCR — Practical Exam Demo") as demo:
        gr.Markdown(
            "# English Handwritten OCR (Essay + Math + Table Bonus)\n"
            "Fine-tuned **Qwen2-VL-2B-Instruct (QLoRA)** with OpenCV shadow removal & deskewing."
        )
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Upload Handwritten Sheet / Table")
                mode_in = gr.Radio(
                    choices=["auto", "essay", "math", "table"],
                    value="auto",
                    label="Recognition Mode",
                )
                prep_in = gr.Checkbox(value=True, label="Apply Shadow Removal, CLAHE & Deskew")
                punct_in = gr.Checkbox(value=False, label="Ignore Punctuation (for CER / WER)")
                ref_in = gr.Textbox(
                    lines=4,
                    label="Optional Reference Answer (for live CER / WER scoring)",
                    placeholder="Paste the agreed English answer here to calculate CER & WER...",
                )
                run_btn = gr.Button("Recognize Handwriting", variant="primary")

            with gr.Column():
                img_out = gr.Image(type="pil", label="Preprocessed Image")
                text_out = gr.Textbox(lines=10, label="Recognized Text / LaTeX / Markdown")
                json_out = gr.Code(language="json", label="Extracted Table JSON (Bonus)")
                score_out = gr.Textbox(label="Live Evaluation Score")

        run_btn.click(
            fn=run_ocr,
            inputs=[img_in, mode_in, prep_in, punct_in, ref_in],
            outputs=[img_out, text_out, json_out, score_out],
        )
    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(share=True)
