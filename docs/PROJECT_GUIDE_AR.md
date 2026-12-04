# دليل المشروع خطوة بخطوة — مسابقة English Handwritten OCR

هذا الدليل يشرح لك بالتفصيل:
1. **المطلوب بالظبط من الدكتور وبشمهندس أحمد**.
2. **ليه صممنا المشروع بالشكل ده**.
3. **خطوات التشغيل على Kaggle GPU من الصفر لحد حفظ الموديل**.
4. **طريقة تقسيم الشغل على فريق من 9–11 طالب**.
5. **كل حاجة هتتسلم يوم الامتحان العملي**.

---

## 1. هو الدكتور وبشمهندس أحمد عاوزين إيه بالظبط؟

بناءً على مواصفات المشروع + التعديلات اللي قلتها:

| البند | المطلوب الرسمي + التعديل | إزاي مشروعنا بيحققه |
|---|---|---|
| **اللغة والمهمة** | **English Handwritten OCR** (التعديل الجديد بدل العربي) | تدريب على خط الإيد الإنجليزي (`Teklia/IAM-line`) + صفحات مقالية متعددة السطور |
| **إلزامي PyTorch + Fine-Tuning** | ممنوع تستخدم موديل جاهز Inference بس — لازم تدريب فعلي بـ PyTorch | عملنا Fine-Tuning فعلي باثنين: **Qwen2-VL-2B (QLoRA + PEFT)** و **TrOCR** للمقارنة |
| **Preprocessing & Augmentation** | إجباري في التقييم | موجود في [src/preprocessing.py](../src/preprocessing.py) و [src/augmentation.py](../src/augmentation.py) |
| **اختبار بشمهندس أحمد (سؤال مقالي)** | هيجيب سؤال مقالي وتكتبوا إجابته بالإنجليزي بخط الإيد ويشوف الموديل بيقرأها صح ولا لأ | الموديل متدرب على **مقالات متعددة السطور** مش سطر واحد بس + إزالة الظلال والميلان بتاع تصوير الموبايل |
| **الزيادة (معادلة رياضية)** | ممكن الإجابة يكون فيها معادلة رياضية | مدمج معانا داتاسيت **Handwritten Math Equations -> LaTeX** داخل التدريب |
| **البونص (استخراج جدول)** | استخراج الداتا من جدول = Bonus Points في المسابقة | الموديل متدرب يطلع أي جدول كـ **Markdown Table** وكمان بيحوله أوتوماتيك لـ **JSON** |
| **التقييم (Metrics)** | **CER** و **WER** + فهم الكود | موجودين في [src/metrics.py](../src/metrics.py) وبيطلعوا رسم بياني جاهز للتقرير |

---

## 2. ليه اختارنا Qwen2-VL-2B (QLoRA) + TrOCR؟

1. **TrOCR (`microsoft/trocr-base-handwritten`)**:
   - ممتاز جداً في قراءة **سطر واحد** إنجليزي بخط الإيد، لكنه لوحده مبيقدرش يقرأ صفحة كاملة فيها جدول أو معادلة معقدة بدون تقطيع السطور الأول.
   - عملناه في [src/train_trocr.py](../src/train_trocr.py) كـ **Baseline Specialist** عشان نحط مقارنة علمية محترمة في التقرير (TrOCR vs Qwen2-VL).
2. **Qwen2-VL-2B-Instruct مع QLoRA (`src/train_qwen2vl_qlora.py`)**:
   - ده الموديل الأساسي للمنافسة: Vision-Language Model بيشتغل على **Kaggle T4 GPU (16GB VRAM)** بفضل التكميم **4-bit NF4** والـ **LoRA**.
   - يقدر يقرأ **فقرة مقالية كاملة متعددة السطور**، ويحوّل **المعادلات لـ LaTeX**، ويطلع **بيانات الجدول كـ Markdown & JSON** من صورة واحدة!
   - والأهم: استخدمنا **Assistant-Only Label Masking (`-100`)** عشان الموديل يتحاسب في الـ Loss على الإجابة المكتوبة فقط (مش على الصورة أو البرومبت).

---

## 3. خطوات التشغيل على Kaggle (واحدة واحدة)

### الخطوة 1: تجهيز الكود على Kaggle
1. ادخل على [Kaggle](https://www.kaggle.com/) واعمل حساب أو سجّل دخول.
2. اضغط **Create -> New Dataset** وارفع فولدر المشروع ده كله (`configs/`, `src/`, `app.py`, `requirements.txt`) وسمّيه مثلاً `english-htr-project`.
3. اضغط **Create -> New Notebook**.
4. من القائمة اليمين (**Notebook Options**):
   - **Accelerator** -> اختار **GPU T4 x2** (أو **GPU T4**).
   - **Internet** -> فعّلها **ON** (مهم عشان تحميل الموديل والداتاسيت من Hugging Face).
   - **Add Input** -> ضيف الـ Dataset اللي رفعته (`english-htr-project`) أو ارفع ملف [Kaggle_English_HTR_Competition.ipynb](../notebooks/Kaggle_English_HTR_Competition.ipynb) مباشرة (File -> Import Notebook).

### الخطوة 2: تشغيل التدريب
شغّل خلايا النوتبوك بالترتيب:
1. خلية تثبيت المكتبات (`pip install -q -r requirements.txt`).
2. خلية معاينة الصور بعد الـ Augmentation والـ Preprocessing (خد منها **Screenshot** عشان التقرير والبرزنتيشن!).
3. خلية تدريب **Qwen2-VL QLoRA**:
   ```bash
   python -m src.train_qwen2vl_qlora --config configs/project_config.yaml
   ```
   - بيحفظ أفضل Adapter تلقائياً في `outputs/qwen2vl-english-htr-qlora/best_adapter`.
4. (اختياري ومهم للتقرير) خلية تدريب **TrOCR**:
   ```bash
   python -m src.train_trocr --config configs/project_config.yaml
   ```
5. خلية التقييم والمقارنة:
   ```bash
   python -m src.evaluate --config configs/project_config.yaml --max-eval 40
   ```
   - بتقارن **قبل الـ Fine-Tuning (Zero-Shot)** vs **بعد الـ Fine-Tuning** وبتطلع:
     - `outputs/eval_summary.json` (أرقام CER و WER و Math Match و Table Cell F1)
     - `outputs/cer_wer_comparison.png` (الرسم البياني جاهز للتقرير!)
     - `outputs/eval_predictions.csv` (أمثلة التوقعات لتحليل الأخطاء).

### الخطوة 3: حفظ الموديل عشان ميتسحش بعد ما تقفل Kaggle!
- قبل ما تقفل الجلسة، اضغط **Save Version -> Save & Run All** أو حمّل فولدر `outputs/qwen2vl-english-htr-qlora/best_adapter` على جهازك أو ارفعه كـ Kaggle Model / Hugging Face Hub.

### الخطوة 4: تجربة الامتحان العملي مع بشمهندس أحمد
- شغّل `python app.py` (على Kaggle هيديك رابط `gradio.live` تقدر تفتحه من موبايلك أو اللاب!).
- لما بشمهندس أحمد يطلب كتابة إجابة السؤال المقالي بالإنجليزي على ورقة:
  1. اكتبوا بخط واضح وبقلم أزرق/أسود غامق على ورقة بيضاء (بلاش إضاءة صفراء أو ظل إيد على الورقة).
  2. صوّر الورقة واقطع الحواف الفاضية بحيث الكلام/المعادلة/الجدول واضحين.
  3. ارفع الصورة في واجهة **Gradio** على وضع `auto` (أو `table` لو جدول صريح) وسيب خيار **Shadow Removal & Deskew** متفعّل.
  4. تقدر كمان تحط الإجابة النصية المتفق عليها في خانة `Reference Answer` عشان يطلع لبشمهندس أحمد نسبة **CER و WER** لايف قدامه!

---

## 4. تقسيم الشغل على الفريق (9 – 11 طالب)

عشان بند **"Each member's contribution"** يكون مقنع وحقيقي يوم المناقشة:

| العضو | المسؤولية والملف في المشروع |
|---|---|
| **1. Data Collection & IAM Pipeline** | تجهيز داتاسيت `Teklia/IAM-line` وكتابة/تجميع بيانات الاختبار ([src/datasets.py](../src/datasets.py)) |
| **2. Essay & Math Dataset Composer** | دمج السطور في مقالات كاملة + ربط داتاسيت المعادلات الرياضية LaTeX ([src/datasets.py](../src/datasets.py)) |
| **3. Table Bonus Dataset Engineer** | ربط `PubTabNet` + مولّد الجداول اليدوية لتحقيق البونص ([src/datasets.py](../src/datasets.py)) |
| **4. Image Preprocessing Lead** | إزالة الظلال، CLAHE، تعديل الميلان Deskew، وتقطيع السطور ([src/preprocessing.py](../src/preprocessing.py)) |
| **5. Data Augmentation Lead** | محاكاة الورق المسطر، ميل الخط، الإضاءة، وسمك القلم ([src/augmentation.py](../src/augmentation.py)) |
| **6. TrOCR Baseline Engineer** | تدريب وتقييم `microsoft/trocr-base-handwritten` كـ Baseline ([src/train_trocr.py](../src/train_trocr.py)) |
| **7. Qwen2-VL QLoRA Lead** | ضبط 4-bit QLoRA وـ `-100` Label Masking وتدريب الموديل الأساسي ([src/train_qwen2vl_qlora.py](../src/train_qwen2vl_qlora.py)) |
| **8. Evaluation & Error Analysis** | حساب CER/WER/Table F1 قبل وبعد التدريب وعمل الرسوم البيانية ([src/evaluate.py](../src/evaluate.py), [src/metrics.py](../src/metrics.py)) |
| **9. Inference & Gradio Demo UI** | بناء واجهة العرض المباشر للامتحان واستخراج JSON للجداول ([src/inference.py](../src/inference.py), [app.py](../app.py)) |
| **10. Technical Report & Formatting** | تجميع التقرير الأكاديمي والنتائج ([docs/TECHNICAL_REPORT_TEMPLATE.md](TECHNICAL_REPORT_TEMPLATE.md)) |
| **11. Presentation & Test Preparation** | تجهيز البرزنتيشن + تحضير نماذج ورقية باليد لاختبار المقال والمعادلة والجدول ([docs/PRESENTATION_OUTLINE.md](PRESENTATION_OUTLINE.md)) |

---

## 5. قائمة الحاجات اللي هتتسلم (Deliverables)

1. **Complete Source Code**:
   - فولدر المشروع كامل + رابط Kaggle Notebook / GitHub Repo + ملفات الـ Adapter المحفوظة (`best_adapter`).
2. **Technical Report (PDF)**:
   - استخدم القالب الجاهز في [docs/TECHNICAL_REPORT_TEMPLATE.md](TECHNICAL_REPORT_TEMPLATE.md) وعبي فيه أرقام `outputs/eval_summary.json` وحط فيه صورة `outputs/cer_wer_comparison.png` وصورة مقارنة الـ Preprocessing/Augmentation.
3. **Project Presentation (PowerPoint / PDF)**:
   - جاهزة خطوتها شريحة بشريحة في [docs/PRESENTATION_OUTLINE.md](PRESENTATION_OUTLINE.md).
4. **Each Member's Contribution**:
   - جدول واضح في آخر التقرير والبرزنتيشن باسم كل طالب، دوره، والملفات اللي اشتغل عليها، ويكون فاهم الجزء بتاعه كويس للمناقشة.
