@echo off
chcp 65001 >nul
echo ============================================================
echo   AI 智能产品图生成器 v3.3 - 完整版打包脚本
echo   支持自定义模型导入 + 视频生成 + AI智能诊断
echo ============================================================
echo.

:: 检查 Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 Python，请先安装 Python 3.10+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo [1/5] 创建虚拟环境...
if not exist venv (
    python -m venv venv
)
call venv\Scripts\activate.bat

echo [2/5] 安装依赖包...
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install pyinstaller

echo [3/5] 收集依赖元数据...
:: 创建 hook 文件解决 metadata 问题
if not exist hooks mkdir hooks

:: PyInstaller hook - 确保 requests/transformers 等包的 metadata 被收集
(
echo # PyInstaller hook: collect all metadata
echo from PyInstaller.utils.hooks import copy_metadata
echo datas = []
echo for pkg in ['requests', 'transformers', 'diffusers', 'accelerate',
echo              'safetensors', 'peft', 'huggingface_hub', 'tokenizers',
echo              'torch', 'torchvision', 'numpy', 'pillow', 'PySide6',
echo              'psutil', 'GPUtil', 'openai', 'httpx', 'regex',
echo              'filelock', 'packaging', 'pyyaml', 'tqdm',
echo              'certifi', 'charset_normalizer', 'idna', 'urllib3']:
echo     try:
echo         datas += copy_metadata(pkg^)
echo     except Exception:
echo         pass
) > hooks\hook-collect-metadata.py

echo [4/5] 打包为 EXE (这需要一些时间)...
pyinstaller --noconfirm --onedir --windowed ^
    --name "AI产品图生成器" ^
    --additional-hooks-dir=hooks ^
    --add-data "core;core" ^
    --add-data "ui;ui" ^
    --add-data "requirements.txt;." ^
    --hidden-import PySide6 ^
    --hidden-import PySide6.QtWidgets ^
    --hidden-import PySide6.QtCore ^
    --hidden-import PySide6.QtGui ^
    --hidden-import PIL ^
    --hidden-import PIL._imaging ^
    --hidden-import PIL.Image ^
    --hidden-import torch ^
    --hidden-import torch.nn ^
    --hidden-import torch.cuda ^
    --hidden-import diffusers ^
    --hidden-import diffusers.pipelines ^
    --hidden-import diffusers.schedulers ^
    --hidden-import transformers ^
    --hidden-import transformers.models ^
    --hidden-import accelerate ^
    --hidden-import safetensors ^
    --hidden-import safetensors.torch ^
    --hidden-import peft ^
    --hidden-import psutil ^
    --hidden-import GPUtil ^
    --hidden-import requests ^
    --hidden-import requests.adapters ^
    --hidden-import httpx ^
    --hidden-import numpy ^
    --hidden-import numpy.core ^
    --hidden-import huggingface_hub ^
    --hidden-import tokenizers ^
    --hidden-import regex ^
    --hidden-import filelock ^
    --hidden-import packaging ^
    --hidden-import packaging.version ^
    --hidden-import packaging.requirements ^
    --hidden-import yaml ^
    --hidden-import tqdm ^
    --hidden-import certifi ^
    --hidden-import charset_normalizer ^
    --hidden-import idna ^
    --hidden-import urllib3 ^
    --hidden-import importlib.metadata ^
    --hidden-import email.message ^
    --hidden-import imageio ^
    --hidden-import zipfile ^
    --hidden-import json ^
    --collect-all PySide6 ^
    --collect-all diffusers ^
    --collect-all transformers ^
    --collect-all accelerate ^
    --collect-all safetensors ^
    --collect-all peft ^
    --collect-all huggingface_hub ^
    --collect-all tokenizers ^
    --copy-metadata requests ^
    --copy-metadata transformers ^
    --copy-metadata diffusers ^
    --copy-metadata accelerate ^
    --copy-metadata safetensors ^
    --copy-metadata peft ^
    --copy-metadata huggingface_hub ^
    --copy-metadata tokenizers ^
    --copy-metadata torch ^
    --copy-metadata numpy ^
    --copy-metadata pillow ^
    --copy-metadata packaging ^
    --copy-metadata filelock ^
    --copy-metadata regex ^
    --copy-metadata tqdm ^
    --copy-metadata pyyaml ^
    --copy-metadata certifi ^
    --copy-metadata charset-normalizer ^
    --copy-metadata idna ^
    --copy-metadata urllib3 ^
    --copy-metadata httpx ^
    --copy-metadata openai ^
    --copy-metadata psutil ^
    --copy-metadata imageio ^
    --copy-metadata GPUtil ^
    main.py

echo [5/5] 打包完成!
echo.
echo ============================================================
echo   EXE 文件位于: dist\AI产品图生成器\
echo   运行: dist\AI产品图生成器\AI产品图生成器.exe
echo.
echo   v3.3 新功能:
echo   - 支持导入用户自己下载的模型文件
echo   - AI视频生成 (文字/图片转视频)
echo   - 模型下载网站导航
echo   - 内存优化: 梯度检查点/组件释放/预编码
echo   - AI智能错误诊断 (自动分析修复建议)
echo   - 参数提示图标 (鼠标悬停查看说明)
echo   - CPU线程限制/梯度累积等高级参数
echo ============================================================
echo.
pause
