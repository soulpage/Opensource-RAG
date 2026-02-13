@echo off
set CHROMA_TELEMETRY_ENABLED=False
set ANONYMIZED_TELEMETRY=False
set CHROMA_DB_ANONYMIZED_TELEMETRY=False
call venv\Scripts\activate
python run_app.py
pause
