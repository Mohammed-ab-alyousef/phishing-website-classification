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
