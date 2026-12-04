# Presentation Outline (12 Slides) & Viva Q&A Prep

## Slide-by-Slide Structure
1. **Title Slide:** Project Title, Team Members (9–11), Course & Instructor Info.
2. **Problem Statement & Exam Challenge:** Reading unconstrained English handwritten essays from phone photos + embedded math equations + table extraction bonus.
3. **System Architecture Overview:** Dual-track design — Track 1 (TrOCR Specialist Baseline) vs. Track 2 (Unified Qwen2-VL-2B QLoRA Engine).
4. **Datasets & Multi-Task Mixing:** IAM-line, Stitched Multi-Line Essays, Handwritten Math (LaTeX), and PubTabNet + Synthetic Handwritten Tables.
5. **Preprocessing Pipeline (Visual Demo):** Before/After photos showing Shadow Removal, Bilateral Denoise, CLAHE, and Deskewing.
6. **Data Augmentation (Visual Demo):** Affine slant/shear, ruled paper overlay, shadow gradients, ink stroke morphology.
7. **Fine-Tuning Methodology (PyTorch + PEFT):** 4-bit NF4 QLoRA, target modules, gradient checkpointing, and `-100` assistant-only label masking.
8. **Evaluation Metrics:** Exact definitions of CER, WER, LaTeX Match, and Table Cell F1.
9. **Quantitative Results:** Comparison Table + `outputs/cer_wer_comparison.png` (Zero-Shot vs. Fine-Tuned).
10. **Bonus Feature Showcase:** Table image -> Markdown Table -> Structured JSON output.
11. **Live Demo / Practical Exam Readiness:** Screenshots (or live Gradio app) reading a handwritten English essay with an equation and table.
12. **Team Contributions & Q&A:** Clear breakdown of all 9–11 members' responsibilities.

---

## Likely Technical Questions in the Oral Discussion (Viva) & How to Answer

1. **Q: Did you actually fine-tune the model or just run pretrained inference?**
   - **A:** We performed actual PyTorch fine-tuning on Kaggle T4 GPU in two tracks: (1) full/Seq2Seq fine-tuning of `microsoft/trocr-base-handwritten` on IAM lines, and (2) 4-bit QLoRA fine-tuning (`peft.LoraConfig`) of `Qwen/Qwen2-VL-2B-Instruct` on multi-task HTR data. We also benchmarked Zero-Shot vs. Fine-Tuned to prove the CER/WER improvement.
2. **Q: Why use `-100` in the labels during Qwen2-VL fine-tuning?**
   - **A:** In PyTorch `CrossEntropyLoss`, `ignore_index=-100` skips those positions during loss and gradient computation. We mask padding tokens, `<|image_pad|>` vision tokens, and the entire user prompt up to `<|im_start|>assistant\n` so the model only learns to predict the transcription/LaTeX/table output.
3. **Q: What is the difference between LoRA and QLoRA, and why did you need QLoRA on Kaggle?**
   - **A:** LoRA freezes the pretrained weights and trains small low-rank adapter matrices ($W + \Delta W = W + BA$) in attention/MLP layers. QLoRA additionally quantizes the frozen base weights to 4-bit NormalFloat (`nf4`) with double quantization, fitting a 2B Vision-Language Model + image tokens comfortably within Kaggle's 16GB T4 VRAM.
4. **Q: Why can't TrOCR alone easily handle the bonus table task or full-page essays?**
   - **A:** TrOCR is trained on single cropped text lines and uses a standard RoBERTa text decoder without 2D structural prompting or multi-task instruction tuning. For full pages it needs brittle horizontal line segmentation, and it cannot output structured 2D Markdown/JSON tables or complex multi-line math expressions reliably.
5. **Q: How does your preprocessing help when taking a phone photo of a handwritten answer?**
   - **A:** Phone photos have uneven hand shadows, slight paper rotation, and low contrast. Morphological background division removes shadows, CLAHE sharpens ink contrast locally, and `minAreaRect` deskewing straightens tilted lines before the image enters the model.
6. **Q: How are CER and WER calculated?**
   - **A:** Both use Levenshtein edit distance (substitutions + deletions + insertions) divided by total reference length—at character level for CER and word level for WER.
