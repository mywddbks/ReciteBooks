@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo 找不到虚拟环境 .venv，请先按 README 创建并安装 requirements.txt。
    exit /b 1
)
".venv\Scripts\python.exe" -m backend.app
