@echo off
cd /d "%~dp0"
echo Iniciando Verificador de Fake News...
start "" "http://127.0.0.1:5000"
python app.py
pause
