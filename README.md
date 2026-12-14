# مشروع بايثون للباك إند (FastAPI)

## تفعيل بيئة العمل (PowerShell)
```powershell
.\.venv\Scripts\Activate.ps1
```

## تشغيل السيرفر في وضع التطوير
```powershell
.\.venv\Scripts\fastapi.exe dev app/main.py
```
بعد التشغيل افتح التوثيق التفاعلي للـ API على:
- http://127.0.0.1:8000/docs

## تشغيل الاختبارات وفحص الكود
```powershell
.\.venv\Scripts\pytest.exe
.\.venv\Scripts\ruff.exe check .
```
