"""
AI 智能产品图生成器 - 主入口
"""
import sys
import os
import importlib.metadata

# ============================================================
# PyInstaller 打包后 metadata 修复
# 打包EXE后 importlib.metadata 找不到部分包的元信息，
# 这里做全局 monkey-patch 让缺失的包不再报错
# ============================================================
_original_metadata = importlib.metadata.metadata

def _patched_metadata(name):
    try:
        return _original_metadata(name)
    except importlib.metadata.PackageNotFoundError:
        # 返回一个空的假 metadata
        from email.message import Message
        m = Message()
        m["Name"] = name
        m["Version"] = "0.0.0"
        return m

importlib.metadata.metadata = _patched_metadata

_original_version = importlib.metadata.version

def _patched_version(name):
    try:
        return _original_version(name)
    except importlib.metadata.PackageNotFoundError:
        return "0.0.0"

importlib.metadata.version = _patched_version

_original_requires = importlib.metadata.requires

def _patched_requires(name):
    try:
        return _original_requires(name)
    except importlib.metadata.PackageNotFoundError:
        return []

importlib.metadata.requires = _patched_requires

# ============================================================

# 确保可以导入项目模块
if getattr(sys, 'frozen', False):
    # PyInstaller 打包后
    base_dir = sys._MEIPASS if hasattr(sys, '_MEIPASS') else os.path.dirname(sys.executable)
    sys.path.insert(0, base_dir)
else:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont
    from ui.main_window import MainWindow

    app = QApplication(sys.argv)

    # 设置全局字体
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)

    # 设置应用信息
    app.setApplicationName("AI智能产品图生成器")
    app.setApplicationVersion("3.3.0")
    app.setOrganizationName("AI Image Generator")

    window = MainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
