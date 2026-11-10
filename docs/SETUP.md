# تشغيل المشروع على الجهاز

البيئة الخاصة بالمشروع موجودة داخل `.venv` ولا ترفع إلى GitHub. إصدارات المكتبات الدقيقة محفوظة في `requirements-lock.txt` بعد التثبيت والتحقق.

## VS Code

1. افتح مجلد المشروع الذي يحتوي README.md وdata وnotebooks.
2. افتح `notebooks/00_environment_check.ipynb`.
3. اختر Kernel: **Phishing Project (Python 3.12)**، أو اختر Python الموجود داخل `.venv/Scripts/python.exe`.
4. شغّل الخلايا أو اختر Run All. الدفتر يفحص المكتبات والرسم والنماذج الثلاثة باستخدام بيانات اصطناعية فقط.

## إعادة إنشاء البيئة

من مجلد المشروع في PowerShell، باستخدام uv المثبت:

```powershell
uv python install 3.12
uv venv --python 3.12 .venv
uv pip sync --python .venv/Scripts/python.exe requirements-lock.txt
.venv/Scripts/python.exe -m ipykernel install --user --name phishing-project --display-name "Phishing Project (Python 3.12)"
.venv/Scripts/python.exe scripts/verify-environment.py
```

الملف المقفل يسجل نسخ البيئة التي تم التحقق منها على Windows وPython 3.12؛ الأجهزة والأنظمة الأخرى قد تحتاج توافقًا مختلفًا.

## النطاق

إضافتا Python وJupyter داخل VS Code وبيئة Python هما الأدوات اللازمة. لا يتطلب الإعداد Anaconda أو Docker أو GPU. فحص البيئة ليس تدريبًا لمشروع التصيّد ولا يتضمن فتح بيانات الاختبار المحجوزة.

## الدفاتر المكتملة

افتح notebooks/Phishing_Classification_Project.ipynb للنسخة المجمعة، أو ملفات 00–09 لكل مرحلة. النتائج والرسومات محفوظة داخل الدفاتر. النماذج الثلاثة محفوظة داخل models/؛ يمكن تشغيل التوقع دون إعادة التدريب.

## إعادة التجارب المكلفة

```powershell
.venv/Scripts/python.exe scripts/run-experiments.py shared
.venv/Scripts/python.exe scripts/run-experiments.py wrappers
.venv/Scripts/python.exe scripts/run-experiments.py diagnostics
.venv/Scripts/python.exe scripts/model-lab-details.py
.venv/Scripts/python.exe scripts/extra-checks.py
.venv/Scripts/python.exe scripts/train-finalists.py
.venv/Scripts/python.exe scripts/evaluate-frozen.py
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/build-notebooks.py
```

تعتمد بعض السكربتات على نتائج سابقة للتكملة دون إعادتها. السكربت النهائي لا يكرر الاختبار إن كانت نتائجه موجودة. لإجراء دراسة جديدة، استخدم نسخة تجارب منفصلة مع بروتوكول جديد؛ لا تحذف النتائج لإعادة اختيار نموذج على الاختبار نفسه.

تجارب kernels الدقيقة وWrappers مقيدة بعينات تدريب موثقة. المقارنة الرسمية الكاملة تستخدم 8 إعدادات لكل نموذج و5 طيات على كل التدريب. ملف scripts/predict.py يستقبل CSV بخصائص مستخرجة مسبقًا، وليس رابط موقع فقط.
