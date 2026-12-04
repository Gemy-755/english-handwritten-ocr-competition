# دليل أسئلة المناقشة الشفوية (إنجليزي + ترجمة وشرح مبسط بالعربي)

> **المشروع:** English Handwritten OCR (قراءة المقالات الإنجليزية المكتوبة بخط اليد + المعادلات الرياضية + بونص استخراج الجداول)  
> **النماذج:** `Qwen/Qwen2-VL-2B-Instruct` (QLoRA) + `microsoft/trocr-base-handwritten` (Baseline)

---

## ملخص سريع قبل ما تبدأ: إحنا عملنا إيه في المشروع ده أصلاً؟
تخيل إن عندك صورة ورقة امتحان مكتوب عليها إجابة إنجليزي بخط الإيد، ممكن يكون فيها معادلة رياضية أو جدول، ومتصورة بالموبايل ففيها ظل أو ميل خفيف:
1. **تنظيف الصورة (`Preprocessing`):** بنشيل الظلال، نوضح الحبر، ونعدل ميل الورقة عشان تبقى واضحة للموديل.
2. **تنويع صور التدريب (`Augmentation`):** في التدريب بس، بنزوّد على الصور سطور كراسة وميلان وظلال وسمك قلم مختلف عشان الموديل يتعود على التصوير الحقيقي.
3. **التدريب (`Fine-Tuning`):** جبنا موديلين متدربين مسبقاً ودرّبناهم فعلياً بـ PyTorch على **Kaggle GPU** (مش مجرد استخدام جاهز):
   - موديل صغير متخصص في سطر واحد اسمه **TrOCR** (للمقارنة).
   - موديل كبير ذكي بيشوف الصور ويفهم النصوص اسمه **Qwen2-VL-2B**، ودرّبناه بطريقة موفرة للذاكرة اسمها **QLoRA** على 4 حاجات مع بعض (سطور، مقالات كاملة، معادلات، وجداول).
4. **التقييم (`Evaluation`):** قسنا دقة الموديل قبل التدريب (Zero-Shot) وبعد التدريب باستخدام **CER** (نسبة غلط الحروف) و **WER** (نسبة غلط الكلمات) ولقينا إن الغلط نزل من **41.39%** إلى **4.80%** في المقالات!

---

## الجزء الأول: أسئلة التدريب وـ PyTorch وـ QLoRA

### Q1: Did you perform actual fine-tuning or just zero-shot inference? How do you prove it?
**الترجمة:** هل درّبتوا الموديل فعلاً (Fine-Tuning) ولا استخدمتوه جاهز (Inference) بس؟ وإزاي تثبت ده؟

- **الإجابة بالإنجليزي:** We performed actual PyTorch fine-tuning on Kaggle GPU (`GPU T4 x2`) across two tracks: `TrOCR` (`Seq2SeqTrainer`) and `Qwen2-VL-2B-Instruct` (`peft` QLoRA on 1,650 multi-task samples, 207 steps, `train_loss=0.1315`). Compared to zero-shot, Essay CER dropped from `41.39%` to `4.80%`, Math Exact Match rose from `42.50%` to `95.00%`, and Table Cell F1 rose from `42.17%` to `80.34%`.
- **الشرح بالعربي (عشان تفهم وتشرح ببساطة):** أيوة عملنا تدريب فعلي بـ PyTorch على كارت شاشة Kaggle في مسارين: درّبنا `TrOCR` على سطور الإنجليزي، ودرّبنا `Qwen2-VL-2B` بـ QLoRA لمدة 207 خطوة والـ Loss نزل لـ `0.1315`. والدليل القاطع قدامنا هو المقارنة قبل وبعد: الموديل قبل التدريب كان غلطه في المقالات `41.39%` (كان بيقف بعد سطرين)، وبعد التدريب بقى غلطه `4.80%` بس، والمعادلات ارتفعت من `42.5%` لـ `95%`!

---

### Q2: What is the difference between LoRA and QLoRA, and why did you use QLoRA on Kaggle?
**الترجمة:** إيه الفرق بين LoRA و QLoRA؟ وليه استخدمتوا QLoRA على Kaggle؟

- **الإجابة بالإنجليزي:** **LoRA** freezes the pretrained weights $W_0$ and trains small low-rank matrices $\Delta W = B \cdot A$ ($r=16, \alpha=32$) — only `18.46M` parameters (`0.829%`) out of `2.23B`. **QLoRA** additionally quantizes the frozen base model to **4-bit NormalFloat (`nf4`)** via `bitsandbytes`, shrinking base VRAM from ~4.5 GB to ~1.5 GB so it fits in Kaggle's 16GB T4 GPU.
- **الشرح بالعربي:** الموديل فيه أكثر من 2 مليار متغير (Parameters)، مستحيل ندربهم كلهم على كارت 16 جيجا في Kaggle:
  - **LoRA:** بتجمّد أوزان الموديل الأصلية، وبتركّب فوقها طبقات صغيرة جداً قابلة للتدريب (`0.829%` بس من حجم الموديل) فالتدريب يبقى سريع وما يستهلكش ذاكرة.
  - **QLoRA:** نفس فكرة LoRA بس بتضغط أوزان الموديل الأصلية لـ **4-bit** (بدل 16-bit)، يعني بتوفر حوالي 75% من الذاكرة (VRAM) عشان الموديل وصور المقالات يشتغلوا براحتهم على Kaggle T4 من غير ما الرام تتملي وتفصل (OOM).

---

### Q3: Why do you set labels to `-100` in `Qwen2VLDataCollator`?
**الترجمة:** ليه بتحطوا القيمة `-100` في الـ Labels جوه `Qwen2VLDataCollator`؟

- **الإجابة بالإنجليزي:** In PyTorch `CrossEntropyLoss`, `ignore_index=-100` skips those positions during loss computation. We mask padding tokens, `<|image_pad|>` vision tokens, and all user prompt tokens up to `<|im_start|>assistant\n` so gradients optimize solely on the target transcription/LaTeX/table.
- **الشرح بالعربي:** في PyTorch، دالة حساب الخطأ (`CrossEntropyLoss`) متبرمجة إنها تتجاهل أي رقم قيمته `-100`. وإحنا بنبعت للموديل: **(الصورة + السؤال "اقرأ النص") + (الإجابة الصحيحة)**. فلو ما حطيناش `-100` على الصورة والسؤال والـ Padding، الموديل هيضيع مجهوده في حفظ سؤالنا بدل ما يتعلم قراءة خط الإيد! فإحنا بنحط `-100` على كل حاجة قبل الإجابة عشان يتحاسب بس على **النص المستخرج**!

---

### Q4: Why did you pin `CUDA_VISIBLE_DEVICES="0"` and use `use_reentrant=False`?
**الترجمة:** ليه ثبتوا كارت شاشة واحد `CUDA_VISIBLE_DEVICES="0"` واستخدمتوا `use_reentrant=False`؟

- **الإجابة بالإنجليزي:** On Kaggle `GPU T4 x2`, Hugging Face `Trainer` tries to wrap a 4-bit `bitsandbytes` model in `DataParallel` across 2 GPUs, which crashes quantized layers; pinning GPU 0 runs clean single-GPU QLoRA. Setting `use_reentrant=False` avoids autograd graph breaks during gradient checkpointing with frozen 4-bit weights.
- **الشرح بالعربي:** في Kaggle لما بنختار `T4 x2` بيبقى فيه كارتين شاشة، و`Trainer` بيحاول يقسم الموديل المضغوط 4-bit عليهم بطريقة `DataParallel` وده بيعمل خطأ تقني مع `bitsandbytes`. فلما بنثبت كارت رقم `0` (`16GB` كافي جداً للـ 2B 4-bit) التدريب بيمشي بسلاسة. أما `use_reentrant=False` فبيمنع تحذيرات وأخطاء حساب المشتقات (Gradients) مع توفير الذاكرة (`gradient_checkpointing`).

---

## الجزء الثاني: اختيار الموديل والمعمارية

### Q5: Why use `Qwen2-VL-2B-Instruct` alongside `TrOCR` instead of `TrOCR` alone?
**الترجمة:** ليه استخدمتوا `Qwen2-VL-2B-Instruct` مع `TrOCR` بدل ما تكتفوا بـ `TrOCR` لوحده؟

- **الإجابة بالإنجليزي:** `TrOCR` (`BEiT` + `RoBERTa`) only reads single cropped lines—it needs brittle line segmentation for essays and cannot output 2D LaTeX or Markdown/JSON tables. `Qwen2-VL-2B` uses a Native Dynamic-Resolution ViT + M-RoPE + LLM, unifying lines, multi-line essays, math, and tables in one model (and achieved lower line CER: `3.52%` vs `5.73%`).
- **الشرح بالعربي:** موديل **TrOCR** ممتاز لكنه مصمم يقرأ **سطر واحد** بس! يعني لو إديتله صفحة مقال فيها 6 سطور أو معادلة رياضية أو جدول (بونص المسابقة)، مبيعرفش يتعامل معاهم لوحده ولازم تقطّع الصورة سطر سطر الأول. أما **Qwen2-VL-2B** فهو موديل متعدد المهام (Vision-Language Model): بيشوف الصفحة كلها بدقتها الأصلية، ويقرأ المقالات الطويلة، ويحول المعادلات لـ LaTeX، ويطلع الجدول منظم كـ Markdown و JSON — وكمان تفوق على TrOCR في السطور الفردية (`3.52%` غلط بدل `5.73%`)!

---

### Q6: How does `smart_resize_for_vlm` work?
**الترجمة:** دالة `smart_resize_for_vlm` بتعمل إيه بالظبط؟

- **الإجابة بالإنجليزي:** It preserves aspect ratio, rounds width and height to multiples of `28` (Qwen2-VL's patch grid), and keeps total pixels between `100,352` and `250,880` so images stay readable without causing CUDA OOM errors.
- **الشرح بالعربي:** موديل Qwen2-VL بيقسّم الصورة لمربعات مقاسها `28×28` بكسل. الدالة دي بتظبط أبعاد أي صورة متصورة بالموبايل عشان تقبل القسمة على `28` من غير ما تمط الصورة أو تبوظ شكل الخط، وفي نفس الوقت بتحط حد أقصى لحجمها (`250,880` بكسل) عشان الصور الكبيرة أوي ما تخلصش رام الـ GPU.

---

## الجزء الثالث: المعالجة وتوليد البيانات

### Q7: How does your preprocessing clean smartphone photos of handwritten paper?
**الترجمة:** خطوة الـ Preprocessing بتنظف صور الورق المتصورة بالموبايل إزاي؟

- **الإجابة بالإنجليزي (`src/preprocessing.py`):**
  1. **Shadow Removal:** Estimates lighting background with morphological closing + Gaussian blur and divides `gray / bg * 255`.
  2. **Bilateral Denoising:** Smooths noise while keeping sharp pen edges.
  3. **CLAHE:** Boosts local ink contrast (`clipLimit=2.0`, `8×8` grid).
  4. **Deskewing:** Uses Otsu threshold + `cv2.minAreaRect` to straighten tilted pages (`±15°`).
- **الشرح بالعربي:** لما تصور ورقة بالموبايل بيبقى فيها **ظل إيدك** أو إضاءة صفراء أو الورقة مايلة شوية:
  1. **إزالة الظل (`Shadow Removal`):** بنحسب لون خلفية الورقة (الظل والإضاءة) ونقسم الصورة عليه، فالورقة ترجع بيضاء صافية والكلام يفضل غامق.
  2. **إزالة التشويش (`Bilateral Filter`):** بينعم خلفية الورقة من غير ما يطمس حروف القلم الرفيعة.
  3. **تحسين التباين (`CLAHE`):** بيغمّق الحبر الباهت في كل جزء من الورقة لوحده.
  4. **تعديل الميلان (`Deskew`):** بيقيس زاوية ميل السطور ويلف الورقة تلقائياً عشان السطور تبقى أفقية ومستقيمة.

---

### Q8: What augmentations did you use and why?
**الترجمة:** إيه الـ Augmentation اللي عملتوه؟ وليه؟

- **الإجابة بالإنجليزي (`src/augmentation.py`):** Affine rotation (`±3.5°`) and shear (`±6°`), perspective warp, ruled notebook lines (`p=0.35`), directional shadow gradient (`p=0.40`), Gaussian noise, and stroke dilation/erosion (`p=0.25`) — applied **only during training** to simulate real exam paper variations.
- **الشرح بالعربي:** أثناء **التدريب فقط** (مش في الاختبار!) بنلعب في صور التدريب عشان الموديل ما يحفظش الصور النظيفة وبس: بنميل الخط شوية (يمين/شمال زي خط الإيد الحقيقي)، نرسم وراه سطور كراسة، نحط عليه ظل متدرج، ونخفف أو نتخّن سمك القلم (قلم جاف vs فلوماستر). كده لما يجي وقت الامتحان الورقة الحقيقية تبقى سهلة عليه!

---

### Q9: How did you build multi-line essays and the bonus table dataset?
**الترجمة:** إزاي جهزتوا داتاسيت المقالات الكاملة وداتاسيت الجداول (البونص)؟

- **الإجابة بالإنجليزي (`src/datasets.py`):** `build_essay_samples` stitches 3–6 real `Teklia/IAM-line` images vertically (embedding a `linxy/LaTeX_OCR` math equation in 30% of pages). For bonus tables, we mix streamed `apoidea/pubtabnet-html` (converted to Markdown) with `build_synthetic_table_samples` (hand-drawn style grids containing IAM handwritten cell crops), and convert output Markdown tables to JSON (`markdown_table_to_json`).
- **الشرح بالعربي:** داتاسيت `IAM-line` فيها سطور مفردة بس! فعملنا مولّد ذكي بياخد 3 لـ 6 سطور حقيقية ويركبهم تحت بعض في صورة صفحة مقال كاملة (وساعات يحط في نصهم معادلة رياضية بخط الإيد!). وبالنسبة لبونص الجداول، خلطنا جداول حقيقية من `PubTabNet` مع جداول مرسومة بخطوط غير منتظمة وحطينا جواها كلمات بخط الإيد، وكمان الكود بيحول جدول الـ Markdown الناتج إلى **JSON** أوتوماتيك.

---

## الجزء الرابع: مقاييس التقييم وتحليل الأخطاء

### Q10: How are CER and WER calculated?
**الترجمة:** إزاي بتحسبوا الـ CER والـ WER؟

- **الإجابة بالإنجليزي (`src/metrics.py`):** Both use Levenshtein Edit Distance (Substitutions $S$ + Deletions $D$ + Insertions $I$) divided by total reference length: **CER** $= (S_c + D_c + I_c)/N_c$ at character level (`3.52%` line, `4.80%` essay), and **WER** $= (S_w + D_w + I_w)/N_w$ at word level (`12.73%` line, `11.23%` essay).
- **الشرح بالعربي:** بنقيس أقل عدد تعديلات (حرف/كلمة اتبدلت أو اتمسحت أو اتضافت) عشان نحول النص اللي الموديل توقعه للنص الصحيح، ونقسمهم على الطول الإجمالي للنص الصحيح:
  - **CER (Character Error Rate):** نسبة الغلط على مستوى **الحروف** (كل ما تقل يبقى أحسن — وصلت عندنا **`3.52%`** في السطور و **`4.80%`** في المقالات).
  - **WER (Word Error Rate):** نسبة الغلط على مستوى **الكلمات** (وصلت عندنا **`11.23%`** في المقالات بعد ما كانت `65.00%` قبل التدريب!).

---

### Q11: Why was Table CER (`67.1%`) high even though Table Cell F1 was `80.34%`?
**الترجمة:** ليه نسبة غلط الحروف في الجدول (`67.1%`) عالية مع إن دقة خلايا الجدول (`Table Cell F1`) وصلت `80.34%`؟

- **الإجابة بالإنجليزي:** Qualitative inspection of `eval_predictions.csv` showed that `apoidea/pubtabnet-html` stores its `html` column as a Python token list (`', '`) rather than plain HTML tags when converted via `str(...)`, inflating character edits on those rows, whereas on clean exam/handwritten tables (`table #0`) QLoRA extracted cells accurately (`80.34%` F1).
- **الشرح بالعربي:** لما فتحنا ملف التوقعات (`eval_predictions.csv`) اكتشفنا إن داتاسيت `apoidea/pubtabnet-html` مخزنة الـ HTML بتاعها كقائمة رموز (List) مش نص عادي، فطلع رموز فاصلة غريبة في نص الإجابة المرجعية. لكن في الجداول الامتحانية اللي بخط الإيد (`table #0`) الموديل قرأ الخلايا بدقة عالية جداً، وده اللي رفع مقياس البونص **Table Cell F1** من `42.17%` إلى **`80.34%`**! (ولو بشمهندس أحمد سألك عن ده، قوليله ده اكتشاف من تحليل الأخطاء بتاعنا وحاطينه في التقرير!).

---

## الجزء الخامس: مراجعة سريعة لكل طالب حسب دوره (11 طالب)

| # | الطالب (السكشن) | الجزء بتاعك | أهم سؤال هيتسألك + إجابته المختصرة عشان تفهمه |
|---|---|---|---|
| 1 | **محمد جمال عثمان** (سكشن 5) | Qwen2-VL QLoRA & Kaggle (`src/train_qwen2vl_qlora.py`) | **س:** ليه استخدمت QLoRA و `-100` وليه ثبت GPU 0؟ **ج:** `4-bit nf4` بتضغط الموديل في 16GB، بنمرن `0.829%` بس من الأوزان (LoRA `r=16`)، `-100` بتمنع حساب Loss على الصورة والسؤال، وGPU 0 بتمنع تعارض `DataParallel` على Kaggle `T4 x2`. |
| 2 | **محمد إيهاب جوده** (سكشن 5) | Preprocessing (`src/preprocessing.py`) | **س:** إزاي بتشيل الظل وتعدل ميل الورقة؟ **ج:** بنقدر الخلفية بالـ `MORPH_CLOSE` والـ Blur ونقسم الصورة عليها لإزالة الظل، وبعدين Bilateral Filter يحافظ على الحواف، و`CLAHE` يقوي الحبر، و`minAreaRect` يقيس الميلان ويعدله. |
| 3 | **محمد وليد شعبان** (سكشن 5) | Augmentation (`src/augmentation.py`) | **س:** ليه ضفت سطور الكراسة وتغيير سمك القلم؟ وهل بنستخدمهم وقت الامتحان؟ **ج:** عشان الموديل يتدرب على ورق مسطر وخطوط مائلة وأقلام رفيعة وتخينة، وبنوقفهم **تماماً** وقت التقييم والامتحان (`augmentor=None`). |
| 4 | **محمد عبد الخالق** (سكشن 5) | TrOCR Baseline (`src/train_trocr.py`) | **س:** إيه هو مكونات TrOCR وليه عملتوه مع Qwen2-VL؟ **ج:** جواه `BEiT` بيشوف الصورة و `RoBERTa` بيكتب النص، درّبناه بـ `Seq2SeqTrainer` كـ Baseline لسطور الإنجليزي (`1.14%` val CER) عشان نقارن بيه مع الموديل الموحد `Qwen2-VL`. |
| 5 | **أسامة محمد حسن** (سكشن 2) | IAM & Essay Composer (`src/datasets.py`) | **س:** إزاي درّبتوا على مقالات كاملة وداتاسيت IAM فيها سطور بس؟ **ج:** استخدمنا `Teklia/IAM-line` وعملنا `build_essay_samples` اللي بيرص 3–6 سطور حقيقية تحت بعض في صفحة مقال، وفي 30% منهم بيزرع معادلة رياضية في النص. |
| 6 | **عمرو علاء احمد** (سكشن 4) | Math & Table Bonus (`src/datasets.py`) | **س:** إزاي جهزت داتاسيت المعادلات والجداول للبونص؟ **ج:** ربطنا `linxy/LaTeX_OCR` للمعادلات مع بدائل، وحولنا جداول `PubTabNet` لـ Markdown بـ `HTMLParser` وخلطناها بجداول مرسومة فيها كلمات من `IAM` عشان الموديل يتعلم الجداول اليدوية. |
| 7 | **اسلام رضا عامر** (سكشن 2) | Metrics & Evaluation (`src/metrics.py`, `src/evaluate.py`) | **س:** إيه الفرق بين CER و WER وإيه مقياس الجداول؟ **ج:** CER بيحسب نسبة تعديلات الحروف وWER نسبة تعديلات الكلمات بـ Levenshtein Distance؛ والموديل نزل Essay CER من `41.39%` لـ `4.80%`، وTable Cell F1 وصل `80.34%`. |
| 8 | **أحمد أبوزيد** (سكشن 1) | Inference & Gradio (`src/inference.py`, `app.py`) | **س:** واجهة الامتحان بتشتغل إزاي وإزاي بتطلع JSON؟ **ج:** بنختار وضع `auto` اللي بيقرأ النص والمعادلة والجدول، ودالة `markdown_table_to_json` بتقرأ أعمدة وصفوف جدول الـ Markdown وتحوله JSON، وبنشغل Gradio جوه `/kaggle/working` عشان القابلية للكتابة. |
| 9 | **خالد محمود الشورى** (سكشن 3) | Technical Report (`Technical_Report_English_HTR.pdf`) | **س:** إيه أهم نتيجة في التقرير وإيه أبرز خطأ لاحظتوه؟ **ج:** الموديل المتدرب هزم Zero-Shot وTrOCR في كل المهام (خصوصاً المقالات والمعادلات 95%)، وأكبر سبب للغلط في جدول PubTabNet كان تخزين الـ HTML كقائمة رموز. |
| 10 | **محمد عبد الحميد** (سكشن 5) | Presentation & Exam QA (`Project_Presentation_English_HTR.pptx`) | **س:** إيه نصايح تصوير ورقة الامتحان عشان الموديل يقرأ بأعلى دقة؟ **ج:** نكتب بخط واضح بقلم غامق على ورقة بيضاء بإضاءة متساوية بدون ظل تقيل، ونقص الحواف الفاضية قبل الرفع على وضع `auto`. |
| 11 | **حذيفة عبدالجواد بدر** (سكشن 2) | Config, Unit Tests & Kaggle Notebook (`configs/project_config.yaml`, `tests/test_pipeline.py`) | **س:** إزاي بتضمنوا إن حسابات CER/WER والجداول شغالة صح قبل الرفع على Kaggle؟ **ج:** عملنا 5 Unit Tests في `tests/test_pipeline.py` بتختبر Levenshtein CER/WER وتطبيع المعادلات وتحويل Markdown إلى JSON، وكله مربوط بإعدادات `project_config.yaml`. |
