$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Error "找不到虚拟环境 .venv，请先按 README 创建并安装 requirements.txt。"
    exit 1
}

& $python -m backend.app
