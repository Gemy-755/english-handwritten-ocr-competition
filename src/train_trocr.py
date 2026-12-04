"""Track 1 Fine-Tuning: TrOCR (BEiT + RoBERTa) for English Handwritten Lines.

Satisfies the PyTorch + Hugging Face Trainer fine-tuning requirement and serves
as the specialist single-line benchmark against the unified Qwen2-VL QLoRA model.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random
from typing import Dict

import numpy as np
import torch
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    default_data_collator,
)
import yaml

from src.augmentation import AugmentationConfig, HandwritingAugmentor
from src.datasets import TrOCRLineDataset, load_iam_line_samples
from src.metrics import compute_cer, compute_wer
from src.preprocessing import DocumentPreprocessor, PreprocessConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> Dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_trocr(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["project"]["seed"])

    ds_cfg = cfg["datasets"]
    tr_cfg = cfg["trocr"]
    prep_cfg = PreprocessConfig(**cfg["preprocessing"])
    aug_cfg = AugmentationConfig(**cfg["augmentation"])

    preprocessor = DocumentPreprocessor(prep_cfg)
    augmentor = HandwritingAugmentor(aug_cfg, seed=cfg["project"]["seed"])

    print(f"[TrOCR] Loading {ds_cfg['iam_dataset']}...")
    train_samples = load_iam_line_samples(
        dataset_name=ds_cfg["iam_dataset"],
        split="train",
        max_samples=ds_cfg["max_iam_train"],
    )
    val_samples = load_iam_line_samples(
        dataset_name=ds_cfg["iam_dataset"],
        split="validation",
        max_samples=ds_cfg["max_iam_val"],
    )
    print(f"[TrOCR] Loaded {len(train_samples)} train / {len(val_samples)} val lines.")

    processor = TrOCRProcessor.from_pretrained(tr_cfg["model_id"])
    model = VisionEncoderDecoderModel.from_pretrained(tr_cfg["model_id"])

    # Configure decoder tokens for fine-tuning
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.generation_config.max_new_tokens = tr_cfg["max_target_length"]
    model.generation_config.early_stopping = True
    model.generation_config.num_beams = 4

    train_dataset = TrOCRLineDataset(
        train_samples,
        processor=processor,
        preprocessor=preprocessor,
        augmentor=augmentor,
        max_target_length=tr_cfg["max_target_length"],
    )
    val_dataset = TrOCRLineDataset(
        val_samples,
        processor=processor,
        preprocessor=preprocessor,
        augmentor=None,
        max_target_length=tr_cfg["max_target_length"],
    )

    def compute_metrics(pred):
        labels_ids = pred.label_ids
        pred_ids = pred.predictions
        pred_ids = np.where(pred_ids != -100, pred_ids, processor.tokenizer.pad_token_id)
        labels_ids = np.where(labels_ids != -100, labels_ids, processor.tokenizer.pad_token_id)

        pred_str = processor.batch_decode(pred_ids, skip_special_tokens=True)
        label_str = processor.batch_decode(labels_ids, skip_special_tokens=True)
        return {
            "cer": compute_cer(pred_str, label_str),
            "wer": compute_wer(pred_str, label_str),
        }

    out_dir = Path(tr_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    use_fp16 = bool(tr_cfg.get("fp16", True) and torch.cuda.is_available())
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        predict_with_generate=True,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=25,
        per_device_train_batch_size=tr_cfg["batch_size"],
        per_device_eval_batch_size=tr_cfg["batch_size"],
        gradient_accumulation_steps=tr_cfg["grad_accum_steps"],
        learning_rate=float(tr_cfg["learning_rate"]),
        num_train_epochs=tr_cfg["epochs"],
        fp16=use_fp16,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        save_total_limit=2,
        report_to="none",
        dataloader_num_workers=2,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        processing_class=processor.tokenizer,
        args=training_args,
        compute_metrics=compute_metrics,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=default_data_collator,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print("[TrOCR] Validation Metrics:", metrics)

    model.save_pretrained(str(out_dir / "best_model"))
    processor.save_pretrained(str(out_dir / "best_model"))
    print(f"[TrOCR] Saved fine-tuned model to {out_dir / 'best_model'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR on English Handwriting")
    parser.add_argument("--config", type=str, default="configs/project_config.yaml")
    args = parser.parse_args()
    train_trocr(args.config)


if __name__ == "__main__":
    main()
