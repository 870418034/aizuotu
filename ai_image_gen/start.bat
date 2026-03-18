@echo off
chcp 65001 >nul
echo ====================================
echo   AI 智能产品图生成器 - 快速启动
echo ====================================
echo.

:: 检查虚拟环境
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
    echo [已激活虚拟环境]
) else (
    echo [提示] 未找到虚拟环境，使用系统 Python
    echo [提示] 建议先运行 build.bat 安装依赖
)

echo [启动应用...]
python main.py

if errorlevel 1 (
    echo.
    echo [错误] 启动失败，请检查依赖是否安装
    echo 运行以下命令安装依赖:
    echo   pip install -r requirements.txt
    pause
)
