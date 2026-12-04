# English Handwritten OCR (HTR) — Deep Learning Course Competition

A complete **PyTorch + Hugging Face** project built for **Kaggle GPU (T4 / P100)** that performs actual fine-tuning of pretrained Vision-Language and Vision-Encoder-Decoder models for **English Handwritten Text Recognition**, including:

- **Handwritten English Essay & Line Recognition** (single-line + stitched multi-line essay pages)
- **Handwritten Mathematical Equation Recognition** (outputs LaTeX)
- **Competition Bonus: Table Data Extraction** (outputs Markdown & structured JSON)
- **Camera-Photo Document Preprocessing & Handwriting Augmentation** (shadow removal, deskew, CLAHE, ruled paper, ink variation)
- **Quantitative Evaluation**: **CER** (Character Error Rate), **WER** (Word Error Rate), Math Exact/Normalized Match, and Table Cell F1

## Architecture Overview

1. **Track 1 — Specialist Baseline (`src/train_trocr.py`)**: Fine-tunes `microsoft/trocr-base-handwritten` (BEiT + RoBERTa) via PyTorch & Hugging Face `Seq2SeqTrainer` on `Teklia/IAM-line` with OpenCV line segmentation for multi-line essays.
2. **Track 2 — Unified Multi-Task Engine (`src/train_qwen2vl_qlora.py`)**: Fine-tunes `Qwen/Qwen2-VL-2B-Instruct` using **PyTorch + PEFT QLoRA (4-bit NF4)** with assistant-only `-100` label masking across 4 tasks:
   - Single-line English HTR (`Teklia/IAM-line`)
   - Multi-line English Handwritten Essays (composed from real IAM lines + optional embedded equations)
   - Handwritten Math Equations (`Azu/Handwritten-Mathematical-Expression-Convert-LaTeX` / `deepcopy/MathWriting-human`)
   - Table Extraction Bonus (`apoidea/pubtabnet-html` + synthetic handwritten-style grid tables)

## Project Structure

```text
├── app.py                                    # Gradio live demo UI for the practical exam
├── configs/
│   └── project_config.yaml                   # All hyperparameters, datasets, and prompts
├── docs/
│   ├── PROJECT_GUIDE_AR.md                   # Complete step-by-step Arabic/English guide & 9-11 member split
│   ├── TECHNICAL_REPORT_TEMPLATE.md          # Academic report template ready to fill with run results
│   └── PRESENTATION_OUTLINE.md               # 12-slide presentation + viva Q&A prep
├── notebooks/
│   └── Kaggle_English_HTR_Competition.ipynb  # Ready-to-run Kaggle GPU notebook
├── src/
│   ├── preprocessing.py                      # Shadow removal, CLAHE, deskew, line segmentation
│   ├── augmentation.py                       # Slant/shear, perspective, ruled lines, ink thickness
│   ├── datasets.py                           # Multi-task datasets, synthetic essays & tables, Qwen2-VL collator
│   ├── metrics.py                            # CER, WER, Math accuracy, Table Cell F1
│   ├── train_trocr.py                        # TrOCR fine-tuning script
│   ├── train_qwen2vl_qlora.py                # Qwen2-VL 2B QLoRA fine-tuning script
│   ├── evaluate.py                           # Zero-shot vs fine-tuned evaluation + report charts
│   └── inference.py                          # Unified exam-day predictor (Essay + Math + Table->JSON)
├── tests/
│   └── test_pipeline.py                      # Unit tests for preprocessing, metrics, tables, and datasets
└── requirements.txt
```

## Quick Start on Kaggle

1. Create a Kaggle Notebook -> **Accelerator: GPU T4 x2** (or T4) -> **Internet: On**.
2. Upload this folder as a Kaggle Dataset or clone your GitHub repo inside the notebook, or directly upload `notebooks/Kaggle_English_HTR_Competition.ipynb`.
3. Install dependencies: `pip install -q -r requirements.txt`
4. Run training:
   - Main model: `python -m src.train_qwen2vl_qlora --config configs/project_config.yaml`
   - Baseline comparison: `python -m src.train_trocr --config configs/project_config.yaml`
5. Evaluate before vs. after fine-tuning:
   - `python -m src.evaluate --config configs/project_config.yaml`
6. Run live practical exam inference:
   - `python -m src.inference --image path/to/exam_photo.jpg --mode auto`
   - Or launch the interactive UI: `python app.py`
