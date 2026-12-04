"""Unified inference pipeline for English Handwritten OCR, Math, and Table Extraction.

Supports:
- Qwen2-VL-2B-Instruct (+ QLoRA adapter) for Essays, Math Equations, and Tables
- TrOCR (+ OpenCV line segmentation) for single-line / multi-line English baseline
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from peft import PeftModel
from PIL import Image
import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    BitsAndBytesConfig,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)
import yaml

from src.datasets import DEFAULT_PROMPTS
from src.metrics import markdown_table_to_json, parse_markdown_table
from src.preprocessing import DocumentPreprocessor, PreprocessConfig, segment_text_lines


def _open_rgb(image_or_path: Union[str, Path, Image.Image]) -> Image.Image:
    if isinstance(image_or_path, Image.Image):
        return image_or_path.convert("RGB")
    return Image.open(image_or_path).convert("RGB")


class Qwen2VLHTRPredictor:
    """Inference wrapper for Qwen2-VL-2B-Instruct (zero-shot or QLoRA fine-tuned)."""

    def __init__(
        self,
        base_model_id: str = "Qwen/Qwen2-VL-2B-Instruct",
        adapter_path: Optional[str] = None,
        prep_config: Optional[PreprocessConfig] = None,
        prompts: Optional[Dict[str, str]] = None,
        use_4bit: bool = True,
    ) -> None:
        self.prep_config = prep_config or PreprocessConfig()
        self.preprocessor = DocumentPreprocessor(self.prep_config)
        self.prompts = prompts or DEFAULT_PROMPTS

        use_cuda = torch.cuda.is_available()
        use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
        dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_cuda else torch.float32)

        bnb_config = None
        if use_4bit and use_cuda:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )

        proc_source = adapter_path if (adapter_path and Path(adapter_path).exists()) else base_model_id
        self.processor = AutoProcessor.from_pretrained(
            proc_source,
            min_pixels=self.prep_config.min_pixels,
            max_pixels=self.prep_config.max_pixels,
        )

        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            quantization_config=bnb_config,
            torch_dtype=dtype,
            device_map="auto" if use_cuda else None,
        )

        if adapter_path and Path(adapter_path).exists():
            self.model = PeftModel.from_pretrained(base_model, adapter_path)
        else:
            self.model = base_model
        self.model.eval()

    @torch.inference_mode()
    def predict(
        self,
        image_or_path: Union[str, Path, Image.Image],
        mode: str = "auto",
        apply_preprocess: bool = True,
        max_new_tokens: int = 512,
    ) -> Dict[str, Any]:
        """Run OCR prediction and return preprocessed image, text, and optional table JSON."""
        raw_image = _open_rgb(image_or_path)
        proc_image = (
            self.preprocessor.process(raw_image, for_vlm=True)
            if apply_preprocess
            else raw_image
        )

        prompt_text = self.prompts.get(mode, self.prompts["auto"])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": proc_image},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        chat_text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[chat_text], images=[proc_image], padding=True, return_tensors="pt"
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        trimmed = generated_ids[:, inputs["input_ids"].shape[1] :]
        output_text = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

        parsed_rows = parse_markdown_table(output_text)
        table_json = markdown_table_to_json(output_text) if len(parsed_rows) >= 2 else ""

        return {
            "text": output_text,
            "table_json": table_json,
            "preprocessed_image": proc_image,
        }


class TrOCRPredictor:
    """Specialist single-line / segmented-essay predictor using fine-tuned TrOCR."""

    def __init__(
        self,
        model_path: str = "microsoft/trocr-base-handwritten",
        prep_config: Optional[PreprocessConfig] = None,
    ) -> None:
        self.preprocessor = DocumentPreprocessor(prep_config or PreprocessConfig())
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = TrOCRProcessor.from_pretrained(model_path)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_path).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def predict_line(self, image: Image.Image, max_new_tokens: int = 128) -> str:
        pixel_values = self.processor(images=image.convert("RGB"), return_tensors="pt").pixel_values
        pixel_values = pixel_values.to(self.device)
        generated_ids = self.model.generate(pixel_values, max_new_tokens=max_new_tokens, num_beams=4)
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def predict_page(
        self,
        image_or_path: Union[str, Path, Image.Image],
        multiline: bool = True,
        apply_preprocess: bool = True,
    ) -> Dict[str, Any]:
        raw_image = _open_rgb(image_or_path)
        proc_image = (
            self.preprocessor.process(raw_image, for_vlm=False)
            if apply_preprocess
            else raw_image
        )
        crops: List[Image.Image] = (
            segment_text_lines(proc_image) if multiline else [proc_image]
        )
        lines = [self.predict_line(crop) for crop in crops]
        return {
            "text": "\n".join(line for line in lines if line),
            "num_lines": len(crops),
            "preprocessed_image": proc_image,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run English Handwritten OCR inference")
    parser.add_argument("--config", type=str, default="configs/project_config.yaml")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "essay", "math", "table"])
    parser.add_argument("--adapter", type=str, default="")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    adapter_path = args.adapter or str(Path(cfg["qwen2_vl"]["output_dir"]) / "best_adapter")
    predictor = Qwen2VLHTRPredictor(
        base_model_id=cfg["qwen2_vl"]["model_id"],
        adapter_path=adapter_path if Path(adapter_path).exists() else None,
        prep_config=PreprocessConfig(**cfg["preprocessing"]),
        prompts=cfg.get("prompts", DEFAULT_PROMPTS),
    )
    res = predictor.predict(args.image, mode=args.mode)
    print("=== RECOGNIZED OUTPUT ===")
    print(res["text"])
    if res["table_json"]:
        print("\n=== EXTRACTED TABLE JSON ===")
        print(res["table_json"])


if __name__ == "__main__":
    main()
