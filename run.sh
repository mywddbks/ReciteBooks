#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

PYTHON=".venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "找不到虚拟环境 .venv（需要 .venv/bin/python），请先按 README 创建并安装 requirements.txt。" >&2
    exit 1
fi

exec "$PYTHON" -m backend.app
