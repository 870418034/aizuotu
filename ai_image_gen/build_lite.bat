@echo off
chcp 65001 >nul
echo ============================================================
echo   AI 产品图生成器 v3.3 - 轻量版打包 (仅API模式)
echo   无需GPU，仅支持在线API生成 + 演示模式
echo ============================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python
    pause
    exit /b 1
)

echo [1/3] 创建虚拟环境并安装轻量依赖...
if not exist venv ( python -m venv venv )
call venv\Scripts\activate.bat
pip install --upgrade pip setuptools wheel
pip install PySide6 Pillow requests psutil openai httpx numpy huggingface_hub packaging tqdm

echo [2/3] 打包为 EXE...
pip install pyinstaller

:: 创建 metadata hook
if not exist hooks mkdir hooks
(
echo from PyInstaller.utils.hooks import copy_metadata
echo datas = []
echo for pkg in ['requests', 'packaging', 'tqdm', 'numpy', 'pillow',
echo              'PySide6', 'psutil', 'openai', 'httpx', 'huggingface_hub',
echo              'certifi', 'charset_normalizer', 'idna', 'urllib3']:
echo     try:
echo         datas += copy_metadata(pkg^)
echo     except Exception:
echo         pass
) > hooks\hook-collect-metadata.py

pyinstaller --noconfirm --onedir --windowed ^
    --name "AI产品图生成器-轻量版" ^
    --additional-hooks-dir=hooks ^
    --add-data "core;core" ^
    --add-data "ui;ui" ^
    --hidden-import PySide6 ^
    --hidden-import PySide6.QtWidgets ^
    --hidden-import PySide6.QtCore ^
    --hidden-import PySide6.QtGui ^
    --hidden-import PIL ^
    --hidden-import psutil ^
    --hidden-import requests ^
    --hidden-import numpy ^
    --hidden-import importlib.metadata ^
    --hidden-import email.message ^
    --collect-all PySide6 ^
    --copy-metadata requests ^
    --copy-metadata packaging ^
    --copy-metadata numpy ^
    --copy-metadata pillow ^
    --copy-metadata psutil ^
    --copy-metadata httpx ^
    --copy-metadata openai ^
    main.py

echo [3/3] 完成!
echo.
echo ============================================================
echo   轻量版EXE: dist\AI产品图生成器-轻量版\
echo ============================================================
pause
