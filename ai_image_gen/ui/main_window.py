"""
主窗口 - AI智能产品图生成器 v3.0
新增: 自定义模型导入, AI视频制作, 模型下载网站
"""
import os
import sys
import time
import json
import threading
from pathlib import Path
from datetime import datetime

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout,
    QTabWidget, QLabel, QPushButton, QComboBox, QLineEdit, QTextEdit,
    QSpinBox, QDoubleSpinBox, QSlider, QProgressBar, QGroupBox,
    QFileDialog, QScrollArea, QSplitter, QListWidget, QListWidgetItem,
    QCheckBox, QRadioButton, QButtonGroup, QStatusBar, QMessageBox,
    QFrame, QSizePolicy, QApplication, QPlainTextEdit, QMenuBar, QMenu,
)
from PySide6.QtCore import Qt, Signal, QObject, QTimer, QSize, QThread, QEvent
from PySide6.QtGui import QPixmap, QImage, QFont, QIcon, QAction, QPainter, QColor

from ui.styles import DARK_STYLE
from core.hardware import get_available_devices, get_system_summary
from core.local_engine import (
    MODEL_PRESETS, get_model_dir, set_model_dir,
    get_custom_models, add_custom_model, remove_custom_model,
    scan_model_files, MODEL_DOWNLOAD_SITES, CUSTOM_MODEL_EXT,
)
from core.api_engine import ALL_PROVIDERS, PROVIDER_DISPLAY, PROVIDER_URLS, PROVIDER_MODELS
from core.video_engine import VIDEO_MODEL_PRESETS
from core.ai_diagnostics import AIDiagnostics


# ==================== 工具函数 ====================
def _tip(text, tooltip):
    """创建带提示图标的标签: '参数名 ⓘ'，鼠标悬停显示说明"""
    lbl = QLabel(f'{text} <span style="color:#f39c12;font-weight:bold;">ⓘ</span>')
    lbl.setToolTip(f'<div style="max-width:300px;">{tooltip}</div>')
    lbl.setTextFormat(Qt.RichText)
    return lbl


# ==================== 自定义事件 ====================
class _ModelLoadedEvent(QEvent):
    _type_id = QEvent.registerEventType()

    def __init__(self, success):
        super().__init__(QEvent.Type(self._type_id))
        self.success = success


# ==================== 信号桥 ====================
class SignalBridge(QObject):
    thinking_signal = Signal(dict)
    progress_signal = Signal(int)
    result_signal = Signal(object)
    status_signal = Signal(str)
    error_signal = Signal(str)


# ==================== 思考面板 ====================
class ThinkingPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        self.title = QLabel("AI 思考过程")
        self.title.setStyleSheet("font-size: 14px; color: #7fdbca; font-weight: bold;")
        header.addWidget(self.title)
        header.addStretch()
        self.clear_btn = QPushButton("清空")
        self.clear_btn.setFixedWidth(60)
        self.clear_btn.clicked.connect(self.clear)
        header.addWidget(self.clear_btn)
        layout.addLayout(header)
        self.text_area = QTextEdit()
        self.text_area.setObjectName("thinkingPanel")
        self.text_area.setReadOnly(True)
        self.text_area.setMinimumHeight(150)
        layout.addWidget(self.text_area)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)

    def append_thinking(self, entry):
        time_str = entry.get("time", "")
        stage = entry.get("stage", "")
        message = entry.get("message", "")
        progress = entry.get("progress", 0)
        stage_colors = {
            "初始化": "#f39c12", "检测": "#3498db", "下载": "#9b59b6",
            "加载": "#2ecc71", "优化": "#1abc9c", "分析": "#e67e22",
            "参数": "#3498db", "编码": "#9b59b6", "噪声": "#95a5a6",
            "去噪": "#e74c3c", "采样": "#f39c12", "解码": "#2ecc71",
            "推理": "#e74c3c", "生成": "#e94560", "完成": "#27ae60",
            "错误": "#e74c3c", "取消": "#e67e22", "种子": "#8e44ad",
            "准备": "#f39c12", "请求": "#3498db", "网络": "#95a5a6",
            "解析": "#1abc9c", "渲染": "#9b59b6", "提示": "#f39c12",
            "参考": "#2980b9", "回退": "#e67e22", "LoRA": "#8e44ad",
            "配置": "#3498db", "训练": "#e94560", "保存": "#27ae60",
            "扫描": "#3498db", "发现": "#2ecc71", "验证": "#1abc9c",
            "跳过": "#95a5a6", "数据": "#9b59b6", "预处理": "#f39c12",
            "尝试": "#e67e22", "路径": "#3498db", "调度": "#1abc9c",
            "信息": "#8899aa", "警告": "#f39c12", "AI辅助": "#ff6b81",
            "目录": "#3498db",
        }
        color = stage_colors.get(stage, "#7fdbca")
        html = (
            f'<span style="color:#555">[{time_str}]</span> '
            f'<span style="color:{color};font-weight:bold">[{stage}]</span> '
            f'<span style="color:#c0c0c0">{message}</span>'
        )
        self.text_area.append(html)
        sb = self.text_area.verticalScrollBar()
        sb.setValue(sb.maximum())
        if progress > 0:
            self.progress.setValue(progress)

    def clear(self):
        self.text_area.clear()
        self.progress.setValue(0)


# ==================== 图像预览 ====================
class ImagePreviewWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setAlignment(Qt.AlignCenter)
        self.container = QWidget()
        self.grid = QGridLayout(self.container)
        self.grid.setSpacing(8)
        self.scroll.setWidget(self.container)
        layout.addWidget(self.scroll)
        self.pil_images = []
        self._add_placeholder()

    def _add_placeholder(self):
        lbl = QLabel("生成的图像将在此处显示")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #555; font-size: 16px; padding: 60px;")
        self.grid.addWidget(lbl, 0, 0)

    def set_images(self, pil_images):
        self._clear_grid()
        self.pil_images = pil_images or []
        if not pil_images:
            self._add_placeholder()
            return
        cols = 2 if len(pil_images) > 1 else 1
        for i, pil_img in enumerate(pil_images):
            row, col = divmod(i, cols)
            label = QLabel()
            label.setAlignment(Qt.AlignCenter)
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            data = pil_img.tobytes()
            qimg = QImage(data, pil_img.width, pil_img.height, pil_img.width * 3, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(qimg)
            max_size = 480 if len(pil_images) > 1 else 700
            pixmap = pixmap.scaled(max_size, max_size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            label.setPixmap(pixmap)
            label.setStyleSheet("border: 2px solid #0f3460; border-radius: 8px; padding: 4px;")
            self.grid.addWidget(label, row, col)

    def _clear_grid(self):
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()


# ==================== AI诊断对话框 ====================
class _DiagnosticsDialog(QMessageBox):
    """AI诊断历史记录对话框"""

    def __init__(self, diagnostics, parent=None):
        super().__init__(parent)
        self.diagnostics = diagnostics
        self.setWindowTitle("AI 智能诊断中心")
        self.setMinimumWidth(600)

        history = diagnostics.get_history()
        if not history:
            self.setText("暂无诊断记录。\n\n当训练或生成发生错误时，系统会自动调用AI分析错误原因并给出修复建议。")
            self.setIcon(QMessageBox.Information)
        else:
            self.setText(f"共 {len(history)} 条诊断记录")
            self.setIcon(QMessageBox.Information)
            detail = ""
            for i, entry in enumerate(reversed(history[-20:])):
                detail += f"{'='*50}\n"
                detail += f"[{entry['time']}] 错误:\n{entry['error']}\n\n"
                if entry.get("diagnosis"):
                    detail += f"诊断结果:\n{entry['diagnosis']}\n\n"
                if entry.get("context"):
                    detail += f"上下文: {entry['context']}\n"
                detail += "\n"
            self.setDetailedText(detail)
            self.setInformativeText("点击 '显示详细信息' 查看完整诊断历史")


# ==================== 主窗口 ====================
class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI 智能产品图生成器 v3.3")
        self.setMinimumSize(1280, 800)
        self.resize(1440, 900)

        self.bridge = SignalBridge()
        self.bridge.thinking_signal.connect(self._on_thinking)
        self.bridge.result_signal.connect(self._on_result)
        self.bridge.status_signal.connect(self._on_status)
        self.bridge.error_signal.connect(self._on_error)

        self._init_engines()
        self.config_path = Path.home() / ".ai_image_gen" / "config.json"
        self.config = {}
        self._load_config()

        self._build_menubar()
        self._build_ui()
        self._build_statusbar()
        self.setStyleSheet(DARK_STYLE)
        self._refresh_hardware()
        self._restore_ui_state()

    # ---- engines ----
    def _init_engines(self):
        try:
            import torch
            from core.local_engine import LocalEngine
            self.local_engine = LocalEngine()
            self.has_real_engine = True
        except ImportError:
            from core.local_engine import DemoLocalEngine
            self.local_engine = DemoLocalEngine()
            self.has_real_engine = False
        try:
            import torch
            from core.trainer import Trainer
            self.trainer = Trainer()
            self.has_real_trainer = True
        except ImportError:
            from core.trainer import DemoTrainer
            self.trainer = DemoTrainer()
            self.has_real_trainer = False
        try:
            import torch
            from core.video_engine import VideoEngine
            self.video_engine = VideoEngine()
            self.has_real_video = True
        except ImportError:
            from core.video_engine import DemoVideoEngine
            self.video_engine = DemoVideoEngine()
            self.has_real_video = False
        try:
            from core.video_engine import DemoVideoTrainer
            self.video_trainer = DemoVideoTrainer()
        except Exception:
            self.video_trainer = None
        self.api_providers = ALL_PROVIDERS
        self.current_api = None
        self.diagnostics = AIDiagnostics()

    # ---- menu ----
    def _build_menubar(self):
        mb = self.menuBar()
        fm = mb.addMenu("文件")
        a = QAction("保存图像", self); a.triggered.connect(self._save_images); fm.addAction(a)
        a = QAction("批量保存", self); a.triggered.connect(self._save_all_images); fm.addAction(a)
        fm.addSeparator()
        a = QAction("退出", self); a.triggered.connect(self.close); fm.addAction(a)
        sm = mb.addMenu("设置")
        a = QAction("刷新硬件信息", self); a.triggered.connect(self._refresh_hardware); sm.addAction(a)
        a = QAction("导入自定义模型", self); a.triggered.connect(self._import_custom_model); sm.addAction(a)
        hm = mb.addMenu("帮助")
        a = QAction("AI智能诊断", self); a.triggered.connect(self._open_diagnostics_panel); hm.addAction(a)
        hm.addSeparator()
        a = QAction("关于", self); a.triggered.connect(self._show_about); hm.addAction(a)

    def _build_statusbar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_label = QLabel("就绪")
        self.status_bar.addWidget(self.status_label)
        self.hw_label = QLabel("")
        self.status_bar.addPermanentWidget(self.hw_label)

    # ---- main UI ----
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        ml = QVBoxLayout(central)
        ml.setContentsMargins(10, 5, 10, 5)

        header = QHBoxLayout()
        t = QLabel("AI 智能产品图生成器")
        t.setStyleSheet("font-size: 22px; color: #e94560; font-weight: bold;")
        header.addWidget(t)
        header.addStretch()
        mode = QLabel("演示模式" if not self.has_real_engine else "完整模式")
        mode.setStyleSheet(f"color: {'#f39c12' if not self.has_real_engine else '#27ae60'}; font-size: 12px;")
        header.addWidget(mode)
        ml.addLayout(header)

        self.tabs = QTabWidget()
        ml.addWidget(self.tabs)
        self._build_generate_tab()
        self._build_api_tab()
        self._build_video_tab()
        self._build_train_tab()
        self._build_settings_tab()

    # ==================== TAB 1: 图像生成 ====================
    def _build_generate_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        left = QWidget(); left.setFixedWidth(380)
        ll = QVBoxLayout(left); ll.setContentsMargins(5, 5, 5, 5)

        # 模型选择
        g = QGroupBox("模型选择"); gl = QVBoxLayout(g)
        r = QHBoxLayout(); r.addWidget(QLabel("生成引擎:"))
        self.engine_combo = QComboBox()
        self.engine_combo.addItems(["本地模型", "在线API"])
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        r.addWidget(self.engine_combo); gl.addLayout(r)

        r = QHBoxLayout(); r.addWidget(QLabel("本地模型:"))
        self.model_combo = QComboBox()
        for key, info in MODEL_PRESETS.items():
            self.model_combo.addItem(info["name"], key)
        # 加载自定义模型
        for cm in get_custom_models():
            self.model_combo.addItem(f"[自定义] {cm['name']}", cm["path"])
        r.addWidget(self.model_combo); gl.addLayout(r)

        r = QHBoxLayout(); r.addWidget(QLabel("计算设备:"))
        self.device_combo = QComboBox()
        r.addWidget(self.device_combo); gl.addLayout(r)

        r = QHBoxLayout()
        self.load_model_btn = QPushButton("加载模型")
        self.load_model_btn.clicked.connect(self._load_model)
        r.addWidget(self.load_model_btn)
        import_btn = QPushButton("导入模型")
        import_btn.setToolTip("导入本地下载的模型文件 (.safetensors/.ckpt/.pt) 或模型目录")
        import_btn.clicked.connect(self._import_custom_model)
        r.addWidget(import_btn)
        gl.addLayout(r)

        self.model_status = QLabel("模型未加载")
        self.model_status.setStyleSheet("color: #e67e22; font-size: 12px;")
        gl.addWidget(self.model_status)
        ll.addWidget(g)

        # 提示词
        g = QGroupBox("提示词"); gl = QVBoxLayout(g)
        gl.addWidget(QLabel("正向提示词:"))
        self.prompt_edit = QTextEdit()
        self.prompt_edit.setPlaceholderText("描述你想要生成的产品图像...\n例如: 一款精美的智能手表，金属表带，蓝色表盘，放在大理石桌面上")
        self.prompt_edit.setMaximumHeight(90)
        gl.addWidget(self.prompt_edit)
        gl.addWidget(QLabel("反向提示词:"))
        self.neg_prompt_edit = QTextEdit()
        self.neg_prompt_edit.setPlaceholderText("不想出现的内容...")
        self.neg_prompt_edit.setMaximumHeight(50)
        self.neg_prompt_edit.setText("low quality, blurry, deformed, watermark, text, ugly")
        gl.addWidget(self.neg_prompt_edit)
        ll.addWidget(g)

        # 参数
        g = QGroupBox("生成参数"); pl = QGridLayout(g)
        pl.addWidget(_tip("宽度:", "生成图像的宽度(像素)。值越大图像越清晰但需要更多内存和时间。推荐512或768。"), 0, 0)
        self.width_spin = QSpinBox(); self.width_spin.setRange(256, 2048); self.width_spin.setSingleStep(64); self.width_spin.setValue(512)
        pl.addWidget(self.width_spin, 0, 1)
        pl.addWidget(_tip("高度:", "生成图像的高度(像素)。与宽度组合决定图像尺寸。SD1.5推荐512x512，SDXL推荐1024x1024。"), 0, 2)
        self.height_spin = QSpinBox(); self.height_spin.setRange(256, 2048); self.height_spin.setSingleStep(64); self.height_spin.setValue(512)
        pl.addWidget(self.height_spin, 0, 3)
        pl.addWidget(_tip("步数:", "去噪推理步数。步数越多细节越好但速度越慢。推荐20-50步。"), 1, 0)
        self.steps_spin = QSpinBox(); self.steps_spin.setRange(1, 150); self.steps_spin.setValue(30)
        pl.addWidget(self.steps_spin, 1, 1)
        pl.addWidget(_tip("引导强度:", "CFG引导系数。越大越贴合提示词但可能过饱和。推荐5-12。"), 1, 2)
        self.guidance_spin = QDoubleSpinBox(); self.guidance_spin.setRange(1.0, 30.0); self.guidance_spin.setSingleStep(0.5); self.guidance_spin.setValue(7.5)
        pl.addWidget(self.guidance_spin, 1, 3)
        pl.addWidget(_tip("种子:", "随机种子。固定种子可复现结果，-1为每次随机。"), 2, 0)
        self.seed_spin = QSpinBox(); self.seed_spin.setRange(-1, 2147483647); self.seed_spin.setValue(-1); self.seed_spin.setSpecialValueText("随机")
        pl.addWidget(self.seed_spin, 2, 1)
        pl.addWidget(_tip("数量:", "一次生成的图像数量。数量越多占用内存越大。"), 2, 2)
        self.num_spin = QSpinBox(); self.num_spin.setRange(1, 8); self.num_spin.setValue(1)
        pl.addWidget(self.num_spin, 2, 3)
        ll.addWidget(g)

        # 参考图
        g = QGroupBox("参考图像 (图生图)"); rgl = QVBoxLayout(g)
        r = QHBoxLayout()
        self.ref_path_edit = QLineEdit(); self.ref_path_edit.setPlaceholderText("选择参考产品图...")
        r.addWidget(self.ref_path_edit)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_ref_image); r.addWidget(b)
        b = QPushButton("清除"); b.setFixedWidth(60); b.clicked.connect(lambda: self.ref_path_edit.clear()); r.addWidget(b)
        rgl.addLayout(r)
        r = QHBoxLayout(); r.addWidget(QLabel("参考强度:"))
        self.ref_strength = QDoubleSpinBox(); self.ref_strength.setRange(0.1, 1.0); self.ref_strength.setSingleStep(0.05); self.ref_strength.setValue(0.7)
        r.addWidget(self.ref_strength); r.addStretch(); rgl.addLayout(r)
        ll.addWidget(g)

        # LoRA
        g = QGroupBox("LoRA 微调权重"); lgl = QHBoxLayout(g)
        self.lora_path_edit = QLineEdit(); self.lora_path_edit.setPlaceholderText("可选: 加载LoRA权重...")
        lgl.addWidget(self.lora_path_edit)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_lora); lgl.addWidget(b)
        ll.addWidget(g)

        # 按钮
        r = QHBoxLayout()
        self.generate_btn = QPushButton("开始生成"); self.generate_btn.setObjectName("primaryBtn"); self.generate_btn.clicked.connect(self._generate)
        r.addWidget(self.generate_btn)
        self.cancel_btn = QPushButton("取消"); self.cancel_btn.setObjectName("dangerBtn"); self.cancel_btn.setEnabled(False); self.cancel_btn.clicked.connect(self._cancel_generate)
        r.addWidget(self.cancel_btn)
        ll.addLayout(r)
        ll.addStretch()
        layout.addWidget(left)

        # 右侧
        sp = QSplitter(Qt.Vertical)
        self.preview = ImagePreviewWidget(); sp.addWidget(self.preview)
        self.gen_thinking = ThinkingPanel(); sp.addWidget(self.gen_thinking)
        sp.setSizes([500, 250])
        layout.addWidget(sp, 1)
        self.tabs.addTab(tab, "图像生成")

    # ==================== TAB 2: 在线API ====================
    def _build_api_tab(self):
        tab = QWidget(); layout = QHBoxLayout(tab)
        left = QWidget(); left.setFixedWidth(400); ll = QVBoxLayout(left)

        g = QGroupBox("API 提供商"); pg = QVBoxLayout(g)
        r = QHBoxLayout(); r.addWidget(QLabel("选择提供商:"))
        self.api_provider_combo = QComboBox()
        for key, display in PROVIDER_DISPLAY.items():
            self.api_provider_combo.addItem(display, key)
        self.api_provider_combo.currentIndexChanged.connect(self._on_api_provider_changed)
        r.addWidget(self.api_provider_combo); pg.addLayout(r)
        pg.addWidget(QLabel("API Key:"))
        self.api_key_edit = QLineEdit(); self.api_key_edit.setEchoMode(QLineEdit.Password)
        self.api_key_edit.setPlaceholderText("输入你的 API Key..."); pg.addWidget(self.api_key_edit)
        pg.addWidget(QLabel("API 地址:"))
        self.api_url_edit = QLineEdit(); self.api_url_edit.setText("https://api.openai.com/v1"); pg.addWidget(self.api_url_edit)
        pg.addWidget(QLabel("模型名称:"))
        self.api_model_edit = QLineEdit(); self.api_model_edit.setText("dall-e-3"); pg.addWidget(self.api_model_edit)
        r = QHBoxLayout()
        b = QPushButton("测试连接"); b.clicked.connect(self._test_api); r.addWidget(b)
        b = QPushButton("保存配置"); b.clicked.connect(self._save_api_config); r.addWidget(b)
        pg.addLayout(r)
        self.api_status = QLabel("未连接"); self.api_status.setStyleSheet("color: #e67e22;"); pg.addWidget(self.api_status)
        ll.addWidget(g)

        g = QGroupBox("API 生成参数"); agg = QVBoxLayout(g)
        agg.addWidget(QLabel("提示词:"))
        self.api_prompt_edit = QTextEdit(); self.api_prompt_edit.setPlaceholderText("描述产品图像..."); self.api_prompt_edit.setMaximumHeight(120)
        agg.addWidget(self.api_prompt_edit)
        r = QHBoxLayout(); r.addWidget(QLabel("尺寸:"))
        self.api_size_combo = QComboBox(); self.api_size_combo.addItems(["1024x1024", "1792x1024", "1024x1792", "512x512"])
        r.addWidget(self.api_size_combo); agg.addLayout(r)
        r = QHBoxLayout(); r.addWidget(QLabel("质量:"))
        self.api_quality_combo = QComboBox(); self.api_quality_combo.addItems(["standard", "hd"])
        r.addWidget(self.api_quality_combo); r.addWidget(QLabel("风格:"))
        self.api_style_combo = QComboBox(); self.api_style_combo.addItems(["vivid", "natural"])
        r.addWidget(self.api_style_combo); agg.addLayout(r)
        self.api_gen_btn = QPushButton("调用API生成"); self.api_gen_btn.setObjectName("primaryBtn"); self.api_gen_btn.clicked.connect(self._api_generate)
        agg.addWidget(self.api_gen_btn)
        ll.addWidget(g)
        ll.addStretch(); layout.addWidget(left)

        sp = QSplitter(Qt.Vertical)
        self.api_preview = ImagePreviewWidget(); sp.addWidget(self.api_preview)
        self.api_thinking = ThinkingPanel(); sp.addWidget(self.api_thinking)
        sp.setSizes([500, 250]); layout.addWidget(sp, 1)
        self.tabs.addTab(tab, "在线API生成")

    # ==================== TAB 3: AI视频制作 ====================
    def _build_video_tab(self):
        tab = QWidget(); layout = QHBoxLayout(tab)
        left = QWidget(); left.setFixedWidth(400); ll = QVBoxLayout(left)

        # 视频模型
        g = QGroupBox("视频模型"); vg = QVBoxLayout(g)
        r = QHBoxLayout(); r.addWidget(QLabel("视频模型:"))
        self.video_model_combo = QComboBox()
        for key, info in VIDEO_MODEL_PRESETS.items():
            self.video_model_combo.addItem(f"{info['name']} - {info['description']}", key)
        r.addWidget(self.video_model_combo); vg.addLayout(r)
        r = QHBoxLayout(); r.addWidget(QLabel("计算设备:"))
        self.video_device_combo = QComboBox()
        r.addWidget(self.video_device_combo); vg.addLayout(r)
        self.load_video_model_btn = QPushButton("加载视频模型")
        self.load_video_model_btn.clicked.connect(self._load_video_model)
        vg.addWidget(self.load_video_model_btn)
        self.video_model_status = QLabel("视频模型未加载")
        self.video_model_status.setStyleSheet("color: #e67e22; font-size: 12px;")
        vg.addWidget(self.video_model_status)
        ll.addWidget(g)

        # 视频提示词
        g = QGroupBox("视频内容"); vcg = QVBoxLayout(g)
        vcg.addWidget(QLabel("提示词:"))
        self.video_prompt_edit = QTextEdit()
        self.video_prompt_edit.setPlaceholderText("描述视频内容...\n例如: 一个智能手表在旋转展示，光线变化，金属质感")
        self.video_prompt_edit.setMaximumHeight(80)
        vcg.addWidget(self.video_prompt_edit)
        vcg.addWidget(QLabel("反向提示词:"))
        self.video_neg_edit = QTextEdit()
        self.video_neg_edit.setPlaceholderText("不想出现的内容...")
        self.video_neg_edit.setMaximumHeight(40)
        self.video_neg_edit.setText("low quality, blurry, watermark, text")
        vcg.addWidget(self.video_neg_edit)
        ll.addWidget(g)

        # 参考图 (图生视频)
        g = QGroupBox("参考图像 (图生视频, 可选)"); rig = QHBoxLayout(g)
        self.video_ref_edit = QLineEdit(); self.video_ref_edit.setPlaceholderText("选择参考图...")
        rig.addWidget(self.video_ref_edit)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_video_ref); rig.addWidget(b)
        b = QPushButton("清除"); b.setFixedWidth(60); b.clicked.connect(lambda: self.video_ref_edit.clear()); rig.addWidget(b)
        ll.addWidget(g)

        # 视频参数
        g = QGroupBox("视频参数"); vpg = QGridLayout(g)
        vpg.addWidget(QLabel("帧数:"), 0, 0)
        self.video_frames_spin = QSpinBox(); self.video_frames_spin.setRange(4, 64); self.video_frames_spin.setValue(16)
        vpg.addWidget(self.video_frames_spin, 0, 1)
        vpg.addWidget(QLabel("FPS:"), 0, 2)
        self.video_fps_spin = QSpinBox(); self.video_fps_spin.setRange(1, 30); self.video_fps_spin.setValue(8)
        vpg.addWidget(self.video_fps_spin, 0, 3)
        vpg.addWidget(QLabel("宽度:"), 1, 0)
        self.video_w_spin = QSpinBox(); self.video_w_spin.setRange(256, 1024); self.video_w_spin.setSingleStep(64); self.video_w_spin.setValue(512)
        vpg.addWidget(self.video_w_spin, 1, 1)
        vpg.addWidget(QLabel("高度:"), 1, 2)
        self.video_h_spin = QSpinBox(); self.video_h_spin.setRange(256, 1024); self.video_h_spin.setSingleStep(64); self.video_h_spin.setValue(512)
        vpg.addWidget(self.video_h_spin, 1, 3)
        vpg.addWidget(QLabel("步数:"), 2, 0)
        self.video_steps_spin = QSpinBox(); self.video_steps_spin.setRange(1, 100); self.video_steps_spin.setValue(25)
        vpg.addWidget(self.video_steps_spin, 2, 1)
        vpg.addWidget(QLabel("引导:"), 2, 2)
        self.video_guidance_spin = QDoubleSpinBox(); self.video_guidance_spin.setRange(1.0, 20.0); self.video_guidance_spin.setValue(7.5)
        vpg.addWidget(self.video_guidance_spin, 2, 3)
        vpg.addWidget(QLabel("种子:"), 3, 0)
        self.video_seed_spin = QSpinBox(); self.video_seed_spin.setRange(-1, 2147483647); self.video_seed_spin.setValue(-1); self.video_seed_spin.setSpecialValueText("随机")
        vpg.addWidget(self.video_seed_spin, 3, 1)
        vpg.addWidget(QLabel("格式:"), 3, 2)
        self.video_format_combo = QComboBox(); self.video_format_combo.addItems(["GIF", "MP4"])
        vpg.addWidget(self.video_format_combo, 3, 3)
        ll.addWidget(g)

        # 生成按钮
        r = QHBoxLayout()
        self.video_gen_btn = QPushButton("生成视频"); self.video_gen_btn.setObjectName("primaryBtn"); self.video_gen_btn.clicked.connect(self._generate_video)
        r.addWidget(self.video_gen_btn)
        self.video_cancel_btn = QPushButton("取消"); self.video_cancel_btn.setObjectName("dangerBtn"); self.video_cancel_btn.setEnabled(False); self.video_cancel_btn.clicked.connect(self._cancel_video)
        r.addWidget(self.video_cancel_btn)
        ll.addLayout(r)

        # 视频训练按钮
        g = QGroupBox("视频学习训练"); vtg = QVBoxLayout(g)
        r = QHBoxLayout()
        r.addWidget(QLabel("训练数据:"))
        self.video_train_dir_edit = QLineEdit(); self.video_train_dir_edit.setPlaceholderText("选择训练图片/视频目录...")
        r.addWidget(self.video_train_dir_edit)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_video_train_dir); r.addWidget(b)
        vtg.addLayout(r)
        r = QHBoxLayout()
        r.addWidget(QLabel("训练提示词:"))
        self.video_train_prompt = QLineEdit(); self.video_train_prompt.setPlaceholderText("产品描述(英文)...")
        r.addWidget(self.video_train_prompt); vtg.addLayout(r)
        r = QHBoxLayout()
        self.video_train_btn = QPushButton("开始视频训练"); self.video_train_btn.clicked.connect(self._start_video_training)
        r.addWidget(self.video_train_btn)
        self.video_train_cancel = QPushButton("停止"); self.video_train_cancel.setEnabled(False); self.video_train_cancel.clicked.connect(self._cancel_video_training)
        r.addWidget(self.video_train_cancel)
        vtg.addLayout(r)
        ll.addWidget(g)

        ll.addStretch(); layout.addWidget(left)

        # 右侧
        sp = QSplitter(Qt.Vertical)
        self.video_preview = ImagePreviewWidget(); sp.addWidget(self.video_preview)
        self.video_thinking = ThinkingPanel(); sp.addWidget(self.video_thinking)
        sp.setSizes([500, 250]); layout.addWidget(sp, 1)
        self.tabs.addTab(tab, "AI视频制作")

    # ==================== TAB 4: AI学习训练 ====================
    def _build_train_tab(self):
        tab = QWidget(); layout = QHBoxLayout(tab)
        left = QWidget(); left.setFixedWidth(420); ll = QVBoxLayout(left)

        # 数据集
        g = QGroupBox("训练数据集 (支持递归扫描子文件夹)"); dg = QVBoxLayout(g)
        dg.addWidget(QLabel("产品图像目录 (含子文件夹):"))
        r = QHBoxLayout()
        self.train_dir_edit = QLineEdit(); self.train_dir_edit.setPlaceholderText("选择包含产品图片的文件夹(含子目录)...")
        r.addWidget(self.train_dir_edit)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_train_dir); r.addWidget(b)
        dg.addLayout(r)
        dg.addWidget(QLabel("产品描述 (默认提示词):"))
        self.train_prompt_edit = QTextEdit()
        self.train_prompt_edit.setPlaceholderText("描述产品特征(英文最佳)...\n例如: high quality product photo, bluetooth earphone, white, metallic")
        self.train_prompt_edit.setMaximumHeight(70)
        dg.addWidget(self.train_prompt_edit)
        self.prepare_btn = QPushButton("准备数据集"); self.prepare_btn.clicked.connect(self._prepare_dataset); dg.addWidget(self.prepare_btn)
        r = QHBoxLayout()
        b = QPushButton("导出训练数据"); b.clicked.connect(self._export_training_data); r.addWidget(b)
        b = QPushButton("导入训练数据"); b.clicked.connect(self._import_training_data); r.addWidget(b)
        dg.addLayout(r)
        self.dataset_status = QLabel("未准备"); self.dataset_status.setStyleSheet("color: #e67e22;"); dg.addWidget(self.dataset_status)
        ll.addWidget(g)

        # 外部AI辅助
        g = QGroupBox("外部AI辅助训练 (可选)"); aig = QVBoxLayout(g)
        self.ai_assist_check = QCheckBox("启用外部AI辅助 (自动为图片生成描述)")
        self.ai_assist_check.setToolTip("勾选后，AI会自动分析每张图片并生成对应的训练提示词")
        aig.addWidget(self.ai_assist_check)
        r = QHBoxLayout(); r.addWidget(QLabel("AI提供商:"))
        self.train_ai_combo = QComboBox()
        for key, display in PROVIDER_DISPLAY.items():
            self.train_ai_combo.addItem(display, key)
        r.addWidget(self.train_ai_combo); aig.addLayout(r)
        r = QHBoxLayout(); r.addWidget(QLabel("API Key:"))
        self.train_ai_key = QLineEdit(); self.train_ai_key.setEchoMode(QLineEdit.Password)
        self.train_ai_key.setPlaceholderText("辅助AI的API Key...")
        r.addWidget(self.train_ai_key); aig.addLayout(r)
        r = QHBoxLayout(); r.addWidget(QLabel("API地址:"))
        self.train_ai_url = QLineEdit(); self.train_ai_url.setPlaceholderText("API Base URL")
        r.addWidget(self.train_ai_url); aig.addLayout(r)
        self.train_ai_combo.currentIndexChanged.connect(self._on_train_ai_changed)
        ll.addWidget(g)

        # 训练参数
        g = QGroupBox("训练参数"); tg = QGridLayout(g)
        tg.addWidget(_tip("基础模型:", "用于训练的基础Stable Diffusion模型。LoRA将在此模型上微调学习新的产品风格。"), 0, 0)
        self.train_model_combo = QComboBox()
        for key, info in MODEL_PRESETS.items():
            self.train_model_combo.addItem(info["name"], key)
        # 加载自定义模型到训练下拉框
        for cm in get_custom_models():
            self.train_model_combo.addItem(f"[自定义] {cm['name']}", cm["path"])
        tg.addWidget(self.train_model_combo, 0, 1, 1, 3)
        tg.addWidget(_tip("训练设备:", "选择CPU或GPU进行训练。GPU训练更快但需要足够显存。CPU训练较慢但内存要求较低。"), 1, 0)
        self.train_device_combo = QComboBox()
        tg.addWidget(self.train_device_combo, 1, 1, 1, 3)
        tg.addWidget(_tip("训练轮数:", "完整遍历训练数据集的次数。轮数越多学习越充分，但过多可能过拟合。推荐50-200。"), 2, 0)
        self.epochs_spin = QSpinBox(); self.epochs_spin.setRange(1, 10000); self.epochs_spin.setValue(100)
        tg.addWidget(self.epochs_spin, 2, 1)
        tg.addWidget(_tip("学习率:", "控制每次权重更新的幅度。太大会不稳定，太小收敛慢。LoRA推荐1e-4到5e-5。"), 2, 2)
        self.lr_spin = QDoubleSpinBox(); self.lr_spin.setRange(0.000001, 0.01); self.lr_spin.setDecimals(6); self.lr_spin.setSingleStep(0.00001); self.lr_spin.setValue(0.0001)
        tg.addWidget(self.lr_spin, 2, 3)
        tg.addWidget(_tip("LoRA Rank:", "LoRA低秩矩阵的维度。越高表达能力越强但参数越多。推荐4-16，内存不足时用2-4。"), 3, 0)
        self.rank_spin = QSpinBox(); self.rank_spin.setRange(1, 128); self.rank_spin.setValue(4)
        tg.addWidget(self.rank_spin, 3, 1)
        tg.addWidget(_tip("LoRA Alpha:", "LoRA的缩放系数。通常设为与Rank相同或2倍。影响LoRA对模型的修改强度。"), 3, 2)
        self.alpha_spin = QSpinBox(); self.alpha_spin.setRange(1, 128); self.alpha_spin.setValue(4)
        tg.addWidget(self.alpha_spin, 3, 3)
        tg.addWidget(_tip("分辨率:", "训练图像缩放到的大小。SD1.5推荐512，SDXL推荐1024。降低分辨率可大幅减少内存占用。"), 4, 0)
        self.train_res_spin = QSpinBox(); self.train_res_spin.setRange(128, 1024); self.train_res_spin.setSingleStep(64); self.train_res_spin.setValue(512)
        tg.addWidget(self.train_res_spin, 4, 1)
        tg.addWidget(_tip("保存间隔:", "每训练多少轮保存一次检查点。方便挑选不同阶段的训练效果。"), 4, 2)
        self.save_steps_spin = QSpinBox(); self.save_steps_spin.setRange(1, 1000); self.save_steps_spin.setValue(50)
        tg.addWidget(self.save_steps_spin, 4, 3)
        tg.addWidget(_tip("输出目录:", "训练结果(LoRA权重)保存位置。每个检查点会创建子目录。"), 5, 0)
        self.train_output_edit = QLineEdit(); self.train_output_edit.setText("./lora_output")
        tg.addWidget(self.train_output_edit, 5, 1, 1, 2)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_train_output); tg.addWidget(b, 5, 3)
        ll.addWidget(g)

        # 高级/内存优化参数
        g = QGroupBox("高级优化 (内存不足时调整)"); ag = QGridLayout(g)
        ag.addWidget(_tip("CPU线程:", "限制CPU使用的线程数。0=自动(使用全部)。内存不足时设为2-4可减少内存占用。"), 0, 0)
        self.cpu_threads_spin = QSpinBox(); self.cpu_threads_spin.setRange(0, 64); self.cpu_threads_spin.setValue(0); self.cpu_threads_spin.setSpecialValueText("自动")
        ag.addWidget(self.cpu_threads_spin, 0, 1)
        ag.addWidget(_tip("梯度累积:", "累积多步梯度再更新一次权重。相当于增大batch但不增加内存。推荐1-8。"), 0, 2)
        self.grad_accum_spin = QSpinBox(); self.grad_accum_spin.setRange(1, 64); self.grad_accum_spin.setValue(1)
        ag.addWidget(self.grad_accum_spin, 0, 3)
        self.grad_ckpt_check = QCheckBox("梯度检查点")
        self.grad_ckpt_check.setChecked(True)
        self.grad_ckpt_check.setToolTip("用时间换空间，大幅减少训练内存占用(约40%)。强烈推荐在内存不足时开启。")
        ag.addWidget(self.grad_ckpt_check, 1, 0, 1, 2)
        self.xformers_check = QCheckBox("xformers加速")
        self.xformers_check.setChecked(True)
        self.xformers_check.setToolTip("启用xformers内存高效注意力(仅GPU有效)。可降低显存使用并加速训练。")
        ag.addWidget(self.xformers_check, 1, 2, 1, 2)
        ag.addWidget(_tip("梯度裁剪:", "防止梯度爆炸。限制梯度的最大范数。推荐1.0。设为0关闭。"), 2, 0)
        self.grad_norm_spin = QDoubleSpinBox(); self.grad_norm_spin.setRange(0, 100); self.grad_norm_spin.setValue(1.0); self.grad_norm_spin.setSingleStep(0.1)
        ag.addWidget(self.grad_norm_spin, 2, 1)
        ll.addWidget(g)

        r = QHBoxLayout()
        self.train_btn = QPushButton("开始训练"); self.train_btn.setObjectName("primaryBtn"); self.train_btn.clicked.connect(self._start_training)
        r.addWidget(self.train_btn)
        self.train_cancel_btn = QPushButton("停止训练"); self.train_cancel_btn.setObjectName("dangerBtn"); self.train_cancel_btn.setEnabled(False); self.train_cancel_btn.clicked.connect(self._cancel_training)
        r.addWidget(self.train_cancel_btn)
        ll.addLayout(r)
        ll.addStretch(); layout.addWidget(left)

        self.train_thinking = ThinkingPanel()
        layout.addWidget(self.train_thinking, 1)
        self.tabs.addTab(tab, "AI学习训练")

    # ==================== TAB 5: 设置 ====================
    def _build_settings_tab(self):
        tab = QWidget()
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        inner = QWidget(); layout = QVBoxLayout(inner)

        # 模型存储路径
        g = QGroupBox("模型存储路径"); mg = QVBoxLayout(g)
        mg.addWidget(QLabel("模型缓存目录:"))
        r = QHBoxLayout()
        self.model_dir_edit = QLineEdit(); self.model_dir_edit.setText(get_model_dir())
        r.addWidget(self.model_dir_edit)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_model_dir); r.addWidget(b)
        mg.addLayout(r)
        b = QPushButton("应用路径"); b.clicked.connect(self._apply_model_dir)
        mg.addWidget(b)
        self.model_dir_status = QLabel(f"当前: {get_model_dir()}")
        self.model_dir_status.setStyleSheet("color: #8899aa; font-size: 11px;")
        mg.addWidget(self.model_dir_status)
        layout.addWidget(g)

        # 自定义模型管理
        g = QGroupBox("自定义模型管理"); cmg = QVBoxLayout(g)
        r = QHBoxLayout()
        b = QPushButton("导入模型文件"); b.clicked.connect(self._import_custom_model); r.addWidget(b)
        b = QPushButton("扫描模型目录"); b.clicked.connect(self._scan_model_dir); r.addWidget(b)
        b = QPushButton("删除选中"); b.clicked.connect(self._remove_selected_model); r.addWidget(b)
        cmg.addLayout(r)
        self.custom_model_list = QListWidget(); self.custom_model_list.setMaximumHeight(150)
        cmg.addWidget(self.custom_model_list)
        self._refresh_custom_model_list()
        layout.addWidget(g)

        # 模型下载网站
        g = QGroupBox("模型下载网站 (点击复制链接)"); dlg = QVBoxLayout(g)
        dlg.addWidget(QLabel("以下网站可下载各类AI模型文件，下载后通过上方导入功能加载:"))
        for site in MODEL_DOWNLOAD_SITES:
            r = QHBoxLayout()
            name_lbl = QLabel(f"<b>{site['name']}</b>")
            name_lbl.setStyleSheet("color: #e94560; font-size: 13px;")
            r.addWidget(name_lbl)
            url_edit = QLineEdit(site["url"]); url_edit.setReadOnly(True)
            url_edit.setStyleSheet("color: #7fdbca; font-size: 12px;")
            r.addWidget(url_edit)
            copy_btn = QPushButton("复制")
            copy_btn.setFixedWidth(50)
            _url = site["url"]
            copy_btn.clicked.connect(lambda checked, u=_url: QApplication.clipboard().setText(u))
            r.addWidget(copy_btn)
            dlg.addLayout(r)
            desc = QLabel(f"  {site['description']}")
            desc.setStyleSheet("color: #8899aa; font-size: 11px; margin-bottom: 4px;")
            dlg.addWidget(desc)
        layout.addWidget(g)

        # 硬件
        g = QGroupBox("硬件信息"); hg = QVBoxLayout(g)
        self.hw_info_text = QTextEdit(); self.hw_info_text.setReadOnly(True); self.hw_info_text.setMaximumHeight(130)
        hg.addWidget(self.hw_info_text)
        b = QPushButton("刷新硬件信息"); b.clicked.connect(self._refresh_hardware); hg.addWidget(b)
        layout.addWidget(g)

        # 默认设置
        g = QGroupBox("默认生成设置"); dg = QGridLayout(g)
        dg.addWidget(QLabel("默认宽度:"), 0, 0)
        self.default_width = QSpinBox(); self.default_width.setRange(256, 2048); self.default_width.setSingleStep(64); self.default_width.setValue(512)
        dg.addWidget(self.default_width, 0, 1)
        dg.addWidget(QLabel("默认高度:"), 0, 2)
        self.default_height = QSpinBox(); self.default_height.setRange(256, 2048); self.default_height.setSingleStep(64); self.default_height.setValue(512)
        dg.addWidget(self.default_height, 0, 3)
        dg.addWidget(QLabel("默认步数:"), 1, 0)
        self.default_steps = QSpinBox(); self.default_steps.setRange(1, 150); self.default_steps.setValue(30)
        dg.addWidget(self.default_steps, 1, 1)
        dg.addWidget(QLabel("默认引导:"), 1, 2)
        self.default_guidance = QDoubleSpinBox(); self.default_guidance.setRange(1.0, 30.0); self.default_guidance.setValue(7.5)
        dg.addWidget(self.default_guidance, 1, 3)
        layout.addWidget(g)

        # 输出
        g = QGroupBox("输出设置"); og = QVBoxLayout(g)
        r = QHBoxLayout(); r.addWidget(QLabel("默认保存目录:"))
        self.output_dir_edit = QLineEdit(); self.output_dir_edit.setText(str(Path.home() / "AI_Images"))
        r.addWidget(self.output_dir_edit)
        b = QPushButton("浏览"); b.setFixedWidth(60); b.clicked.connect(self._browse_output_dir); r.addWidget(b)
        og.addLayout(r)
        r = QHBoxLayout(); r.addWidget(QLabel("图像格式:"))
        self.format_combo = QComboBox(); self.format_combo.addItems(["PNG", "JPEG", "WEBP", "BMP"])
        r.addWidget(self.format_combo); r.addStretch(); og.addLayout(r)
        layout.addWidget(g)

        b = QPushButton("保存所有设置"); b.setObjectName("primaryBtn"); b.clicked.connect(self._save_all_settings)
        layout.addWidget(b)
        layout.addStretch()

        scroll.setWidget(inner)
        tab_layout = QVBoxLayout(tab)
        tab_layout.setContentsMargins(0, 0, 0, 0)
        tab_layout.addWidget(scroll)
        self.tabs.addTab(tab, "系统设置")

    # ==================== 事件处理 ====================
    def _on_thinking(self, entry):
        idx = self.tabs.currentIndex()
        panels = {0: self.gen_thinking, 1: self.api_thinking, 2: self.video_thinking, 3: self.train_thinking}
        panel = panels.get(idx)
        if panel:
            panel.append_thinking(entry)

    def _on_result(self, images):
        idx = self.tabs.currentIndex()
        if idx == 0:
            self.preview.set_images(images)
            self.generate_btn.setEnabled(True); self.cancel_btn.setEnabled(False)
        elif idx == 1:
            self.api_preview.set_images(images)
            self.api_gen_btn.setEnabled(True)
        elif idx == 2:
            self.video_preview.set_images(images)
            self.video_gen_btn.setEnabled(True); self.video_cancel_btn.setEnabled(False)

    def _on_status(self, msg):
        self.status_label.setText(msg)

    def _on_error(self, msg):
        QMessageBox.warning(self, "错误", msg)

    def _on_engine_changed(self, index):
        local = index == 0
        self.model_combo.setEnabled(local); self.device_combo.setEnabled(local); self.load_model_btn.setEnabled(local)

    def _on_api_provider_changed(self, index):
        key = self.api_provider_combo.currentData()
        self.api_url_edit.setText(PROVIDER_URLS.get(key, ""))
        self.api_model_edit.setText(PROVIDER_MODELS.get(key, ""))
        saved_key = self.config.get(f"api_{key}_key", "")
        if saved_key:
            self.api_key_edit.setText(saved_key)

    def _on_train_ai_changed(self, index):
        key = self.train_ai_combo.currentData()
        self.train_ai_url.setText(PROVIDER_URLS.get(key, ""))

    # ==================== 硬件 ====================
    def _refresh_hardware(self):
        summary = get_system_summary()
        self.hw_label.setText(summary.split("\n")[0] if summary else "")
        if hasattr(self, "hw_info_text"):
            self.hw_info_text.setHtml(f'<pre style="color: #7fdbca; font-size: 13px;">{summary}</pre>')
        self.device_combo.clear()
        devices = get_available_devices()
        for d in devices:
            self.device_combo.addItem(d["name"], d["id"])
        if hasattr(self, "video_device_combo"):
            self.video_device_combo.clear()
            for d in devices:
                self.video_device_combo.addItem(d["name"], d["id"])
        if hasattr(self, "train_device_combo"):
            self.train_device_combo.clear()
            for d in devices:
                self.train_device_combo.addItem(d["name"], d["id"])

    # ==================== 模型路径 ====================
    def _browse_model_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择模型存储目录")
        if d:
            self.model_dir_edit.setText(d)

    def _apply_model_dir(self):
        path = self.model_dir_edit.text().strip()
        if not path:
            return
        os.makedirs(path, exist_ok=True)
        set_model_dir(path)
        self.model_dir_status.setText(f"已设置: {path}")
        self.model_dir_status.setStyleSheet("color: #27ae60; font-size: 11px;")
        self.bridge.status_signal.emit(f"模型目录已设置为: {path}")

    # ==================== 自定义模型导入 ====================
    def _import_custom_model(self):
        """导入用户自己的模型文件或目录"""
        choice = QMessageBox.question(
            self, "导入模型",
            "请选择导入方式:\n\n[Yes] 导入模型文件 (.safetensors / .ckpt / .pt)\n[No] 导入模型目录 (Diffusers格式)",
            QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel,
        )
        if choice == QMessageBox.Cancel:
            return

        if choice == QMessageBox.Yes:
            path, _ = QFileDialog.getOpenFileName(
                self, "选择模型文件", "",
                "模型文件 (*.safetensors *.ckpt *.pt *.bin);;所有文件 (*)"
            )
        else:
            path = QFileDialog.getExistingDirectory(self, "选择模型目录")

        if not path:
            return

        name = Path(path).stem if os.path.isfile(path) else Path(path).name
        model_type = "diffusers" if os.path.isdir(path) else "checkpoint"
        add_custom_model(name, path, model_type)

        # 更新下拉框
        self._refresh_model_combos()
        self._refresh_custom_model_list()
        self.bridge.status_signal.emit(f"已导入自定义模型: {name}")
        QMessageBox.information(self, "导入成功", f"模型已导入:\n名称: {name}\n路径: {path}\n\n可在图像生成标签页中选择使用")

    def _refresh_model_combos(self):
        """刷新所有模型下拉框"""
        current = self.model_combo.currentData()
        self.model_combo.clear()
        for key, info in MODEL_PRESETS.items():
            self.model_combo.addItem(info["name"], key)
        for cm in get_custom_models():
            self.model_combo.addItem(f"[自定义] {cm['name']}", cm["path"])
        # 恢复选择
        idx = self.model_combo.findData(current)
        if idx >= 0:
            self.model_combo.setCurrentIndex(idx)

        # 训练模型下拉框
        if hasattr(self, "train_model_combo"):
            current_t = self.train_model_combo.currentData()
            self.train_model_combo.clear()
            for key, info in MODEL_PRESETS.items():
                self.train_model_combo.addItem(info["name"], key)
            for cm in get_custom_models():
                self.train_model_combo.addItem(f"[自定义] {cm['name']}", cm["path"])
            idx_t = self.train_model_combo.findData(current_t)
            if idx_t >= 0:
                self.train_model_combo.setCurrentIndex(idx_t)

    def _refresh_custom_model_list(self):
        """刷新设置页自定义模型列表"""
        if not hasattr(self, "custom_model_list"):
            return
        self.custom_model_list.clear()
        for cm in get_custom_models():
            item = QListWidgetItem(f"{cm['name']}  [{cm.get('type', 'checkpoint')}]  ->  {cm['path']}")
            item.setData(Qt.UserRole, cm["path"])
            self.custom_model_list.addItem(item)

    def _remove_selected_model(self):
        """从列表中删除选中的自定义模型"""
        item = self.custom_model_list.currentItem()
        if not item:
            QMessageBox.information(self, "提示", "请先选择要删除的模型"); return
        path = item.data(Qt.UserRole)
        remove_custom_model(path)
        self._refresh_custom_model_list()
        self._refresh_model_combos()
        self.bridge.status_signal.emit("已移除自定义模型")

    def _scan_model_dir(self):
        """扫描指定目录中的模型文件并批量导入"""
        d = QFileDialog.getExistingDirectory(self, "选择模型目录进行扫描")
        if not d:
            return
        found = scan_model_files(d)
        if not found:
            QMessageBox.information(self, "扫描结果", "该目录下未找到模型文件"); return
        msg = f"找到 {len(found)} 个模型:\n\n"
        for f in found[:20]:
            size_str = f" ({f['size_mb']}MB)" if f["size_mb"] > 0 else ""
            msg += f"  {f['name']}{size_str}\n"
        if len(found) > 20:
            msg += f"\n  ...还有 {len(found) - 20} 个"
        msg += "\n是否全部导入?"
        if QMessageBox.question(self, "扫描结果", msg) == QMessageBox.Yes:
            for f in found:
                add_custom_model(f["name"], f["path"], f["type"])
            self._refresh_model_combos()
            self._refresh_custom_model_list()
            self.bridge.status_signal.emit(f"已导入 {len(found)} 个模型")

    # ==================== 本地生成 ====================
    def _load_model(self):
        model_key = self.model_combo.currentData()
        device = self.device_combo.currentData() or "cpu"
        self.model_status.setText("正在加载..."); self.model_status.setStyleSheet("color: #3498db;")
        self.load_model_btn.setEnabled(False)

        def _do():
            self.local_engine.set_thinking_callback(lambda e: self.bridge.thinking_signal.emit(e))
            success = self.local_engine.load_model(model_key, device)
            if success:
                self.bridge.status_signal.emit(f"模型已加载: {model_key} @ {device}")
            else:
                self.bridge.error_signal.emit("模型加载失败，请查看思考面板")
            QApplication.instance().postEvent(self, _ModelLoadedEvent(success))

        threading.Thread(target=_do, daemon=True).start()

    def _generate(self):
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请输入提示词"); return
        if self.engine_combo.currentIndex() == 0 and self.local_engine.current_model is None:
            QMessageBox.warning(self, "提示", "请先加载模型"); return
        self.generate_btn.setEnabled(False); self.cancel_btn.setEnabled(True); self.gen_thinking.clear()
        neg = self.neg_prompt_edit.toPlainText().strip()
        w, h, s, g_s, seed, n = self.width_spin.value(), self.height_spin.value(), self.steps_spin.value(), self.guidance_spin.value(), self.seed_spin.value(), self.num_spin.value()
        ref = self.ref_path_edit.text().strip() or None
        ref_s = self.ref_strength.value()
        lora = self.lora_path_edit.text().strip()

        def _do():
            self.local_engine.set_thinking_callback(lambda e: self.bridge.thinking_signal.emit(e))
            if lora:
                self.local_engine.load_lora(lora)
            images = self.local_engine.generate(prompt=prompt, negative_prompt=neg, width=w, height=h, steps=s, guidance_scale=g_s, seed=seed, num_images=n, reference_image=ref, reference_strength=ref_s)
            self.bridge.result_signal.emit(images)
            self.bridge.status_signal.emit("生成完成" if images else "生成失败")

        threading.Thread(target=_do, daemon=True).start()

    def _cancel_generate(self):
        self.local_engine.cancel(); self.cancel_btn.setEnabled(False)

    # ==================== API 生成 ====================
    def _test_api(self):
        key = self.api_provider_combo.currentData()
        api_key = self.api_key_edit.text().strip()
        if not api_key:
            QMessageBox.warning(self, "提示", "请输入 API Key"); return
        cls = self.api_providers.get(key)
        provider = cls(api_key=api_key, base_url=self.api_url_edit.text().strip())
        self.api_status.setText("测试中..."); self.api_status.setStyleSheet("color: #3498db;")

        def _do():
            ok, msg = provider.test_connection()
            def _update_ui():
                if ok:
                    self.api_status.setText(f"已连接: {msg}"); self.api_status.setStyleSheet("color: #27ae60;")
                else:
                    self.api_status.setText(f"失败: {msg}"); self.api_status.setStyleSheet("color: #e74c3c;")
            QTimer.singleShot(0, _update_ui)

        threading.Thread(target=_do, daemon=True).start()

    def _save_api_config(self):
        key = self.api_provider_combo.currentData()
        self.config[f"api_{key}_key"] = self.api_key_edit.text().strip()
        self.config[f"api_{key}_url"] = self.api_url_edit.text().strip()
        self._save_config()
        self.bridge.status_signal.emit("API配置已保存")

    def _api_generate(self):
        prompt = self.api_prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请输入提示词"); return
        api_key = self.api_key_edit.text().strip()
        if not api_key:
            QMessageBox.warning(self, "提示", "请输入 API Key"); return
        key = self.api_provider_combo.currentData()
        url = self.api_url_edit.text().strip()
        model = self.api_model_edit.text().strip()
        size = self.api_size_combo.currentText()
        quality = self.api_quality_combo.currentText()
        style = self.api_style_combo.currentText()
        self.api_gen_btn.setEnabled(False); self.api_thinking.clear()
        cls = self.api_providers.get(key)
        provider = cls(api_key=api_key, base_url=url)
        if hasattr(provider, "model_name"):
            provider.model_name = model

        def _do():
            from core.local_engine import ThinkingLogger
            thinking = ThinkingLogger(lambda e: self.bridge.thinking_signal.emit(e))
            if key == "openai":
                images = provider.generate(prompt=prompt, model=model, size=size, quality=quality, style=style, thinking=thinking)
            else:
                images = provider.generate(prompt=prompt, model=model, thinking=thinking)
            self.bridge.result_signal.emit(images)
            self.bridge.status_signal.emit("API生成完成" if images else "API生成失败")

        threading.Thread(target=_do, daemon=True).start()

    # ==================== 视频生成 ====================
    def _load_video_model(self):
        model_key = self.video_model_combo.currentData()
        device = self.video_device_combo.currentData() or "cpu"
        self.video_model_status.setText("加载中..."); self.video_model_status.setStyleSheet("color: #3498db;")
        self.load_video_model_btn.setEnabled(False)

        def _do():
            self.video_engine.set_thinking_callback(lambda e: self.bridge.thinking_signal.emit(e))
            success = self.video_engine.load_model(model_key, device)
            def _update_ui():
                if success:
                    self.video_model_status.setText(f"已加载: {model_key}")
                    self.video_model_status.setStyleSheet("color: #27ae60;")
                else:
                    self.video_model_status.setText("加载失败")
                    self.video_model_status.setStyleSheet("color: #e74c3c;")
                self.load_video_model_btn.setEnabled(True)
            QTimer.singleShot(0, _update_ui)
            self.bridge.status_signal.emit(f"视频模型已加载: {model_key}" if success else "视频模型加载失败")

        threading.Thread(target=_do, daemon=True).start()

    def _generate_video(self):
        prompt = self.video_prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请输入视频提示词"); return
        if self.video_engine.current_model is None:
            QMessageBox.warning(self, "提示", "请先加载视频模型"); return

        self.video_gen_btn.setEnabled(False); self.video_cancel_btn.setEnabled(True)
        self.video_thinking.clear()

        # 更新配置
        cfg = self.video_engine.config
        cfg.num_frames = self.video_frames_spin.value()
        cfg.fps = self.video_fps_spin.value()
        cfg.width = self.video_w_spin.value()
        cfg.height = self.video_h_spin.value()
        cfg.num_inference_steps = self.video_steps_spin.value()
        cfg.guidance_scale = self.video_guidance_spin.value()
        cfg.seed = self.video_seed_spin.value()

        neg = self.video_neg_edit.toPlainText().strip()
        ref = self.video_ref_edit.text().strip() or None

        def _do():
            self.video_engine.set_thinking_callback(lambda e: self.bridge.thinking_signal.emit(e))
            frames = self.video_engine.generate_video(
                prompt=prompt, negative_prompt=neg, reference_image=ref
            )
            if frames:
                # 显示首帧/部分帧作为预览
                preview_frames = frames[::max(1, len(frames) // 4)][:4]
                self.bridge.result_signal.emit(preview_frames)

                # 自动保存
                output_dir = self.output_dir_edit.text().strip() if hasattr(self, "output_dir_edit") else str(Path.home() / "AI_Images")
                os.makedirs(output_dir, exist_ok=True)
                fmt = self.video_format_combo.currentText().lower()
                from datetime import datetime as _dt
                out_path = os.path.join(output_dir, f"video_{_dt.now().strftime('%Y%m%d_%H%M%S')}.{fmt}")
                saved = self.video_engine.save_video(frames, out_path)
                if saved:
                    self.bridge.status_signal.emit(f"视频已保存: {saved}")
                else:
                    self.bridge.status_signal.emit("视频生成完成 (保存失败)")
            else:
                self.bridge.status_signal.emit("视频生成失败")
            self.video_gen_btn.setEnabled(True); self.video_cancel_btn.setEnabled(False)

        threading.Thread(target=_do, daemon=True).start()

    def _cancel_video(self):
        self.video_engine.cancel(); self.video_cancel_btn.setEnabled(False)

    def _browse_video_ref(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择参考图像", "", "图像 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if p: self.video_ref_edit.setText(p)

    def _browse_video_train_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择视频训练数据目录")
        if d: self.video_train_dir_edit.setText(d)

    def _start_video_training(self):
        if self.video_trainer is None:
            QMessageBox.warning(self, "提示", "视频训练模块未就绪"); return
        d = self.video_train_dir_edit.text().strip()
        if not d:
            QMessageBox.warning(self, "提示", "请选择训练数据目录"); return
        self.video_trainer.config.train_data_dir = d
        self.video_trainer.config.instance_prompt = self.video_train_prompt.text().strip()
        self.video_trainer.config.device = self.video_device_combo.currentData() or "cpu"

        self.video_train_btn.setEnabled(False); self.video_train_cancel.setEnabled(True)
        self.video_thinking.clear()

        def _do():
            self.video_trainer.set_thinking_callback(lambda e: self.bridge.thinking_signal.emit(e))
            ok = self.video_trainer.start_training()
            QTimer.singleShot(0, lambda: (
                self.video_train_btn.setEnabled(True),
                self.video_train_cancel.setEnabled(False),
            ))
            self.bridge.status_signal.emit("视频训练完成" if ok else "视频训练停止")

        threading.Thread(target=_do, daemon=True).start()

    def _cancel_video_training(self):
        if self.video_trainer:
            self.video_trainer.cancel()

    # ==================== 训练 ====================
    def _get_train_ai_provider(self):
        """获取训练用的AI辅助提供商实例"""
        if not self.ai_assist_check.isChecked():
            return None
        key = self.train_ai_combo.currentData()
        api_key = self.train_ai_key.text().strip()
        url = self.train_ai_url.text().strip()
        if not api_key:
            return None
        cls = ALL_PROVIDERS.get(key)
        if cls:
            return cls(api_key=api_key, base_url=url)
        return None

    def _prepare_dataset(self):
        d = self.train_dir_edit.text().strip()
        if not d:
            QMessageBox.warning(self, "提示", "请选择训练图像目录"); return
        prompt = self.train_prompt_edit.toPlainText().strip()
        self.train_thinking.clear()
        ai = self._get_train_ai_provider()
        self.trainer.config.use_ai_assist = self.ai_assist_check.isChecked()

        def _do():
            self.trainer.set_thinking_callback(lambda e: self.bridge.thinking_signal.emit(e))
            ok, imgs = self.trainer.prepare_dataset(d, prompt, ai_provider=ai)
            def _update_ui():
                if ok:
                    self.dataset_status.setText(f"已准备: {len(imgs)} 张图像")
                    self.dataset_status.setStyleSheet("color: #27ae60;")
                else:
                    self.dataset_status.setText("准备失败")
                    self.dataset_status.setStyleSheet("color: #e74c3c;")
            QTimer.singleShot(0, _update_ui)
            self.bridge.status_signal.emit(f"数据集: {len(imgs)} 张图像" if ok else "数据集准备失败")

        threading.Thread(target=_do, daemon=True).start()

    def _start_training(self):
        d = self.train_dir_edit.text().strip()
        if not d:
            QMessageBox.warning(self, "提示", "请选择训练图像目录"); return
        cfg = self.trainer.config
        cfg.model_name = self.train_model_combo.currentData()
        cfg.train_data_dir = d
        cfg.output_dir = self.train_output_edit.text().strip()
        cfg.num_train_epochs = self.epochs_spin.value()
        cfg.learning_rate = self.lr_spin.value()
        cfg.lora_rank = self.rank_spin.value()
        cfg.lora_alpha = self.alpha_spin.value()
        cfg.resolution = self.train_res_spin.value()
        cfg.save_steps = self.save_steps_spin.value()
        cfg.instance_prompt = self.train_prompt_edit.toPlainText().strip()
        cfg.device = self.train_device_combo.currentData() if self.train_device_combo.count() > 0 else "cpu"
        cfg.use_ai_assist = self.ai_assist_check.isChecked()
        cfg.ai_provider_key = self.train_ai_combo.currentData()
        cfg.ai_api_key = self.train_ai_key.text().strip()
        cfg.ai_base_url = self.train_ai_url.text().strip()
        # 高级优化参数
        cfg.cpu_threads = self.cpu_threads_spin.value()
        cfg.gradient_accumulation_steps = self.grad_accum_spin.value()
        cfg.gradient_checkpointing = self.grad_ckpt_check.isChecked()
        cfg.xformers = self.xformers_check.isChecked()
        cfg.max_grad_norm = self.grad_norm_spin.value()

        self.train_btn.setEnabled(False); self.train_cancel_btn.setEnabled(True); self.train_thinking.clear()
        ai = self._get_train_ai_provider()

        def _do():
            self.trainer.set_thinking_callback(lambda e: self.bridge.thinking_signal.emit(e))
            ok = self.trainer.start_training(ai_provider=ai)
            # 使用信号通知主线程更新UI（避免跨线程操作控件）
            if ok:
                self.bridge.status_signal.emit("训练完成")
            else:
                self.bridge.status_signal.emit("训练停止")
                # 自动诊断错误
                last_logs = self.trainer.thinking.logs
                err_logs = [l for l in last_logs if l.get("stage") == "错误"]
                if err_logs:
                    err_msg = err_logs[-1].get("message", "")
                    self._auto_diagnose(err_msg, "LoRA训练")
            QTimer.singleShot(0, lambda: (
                self.train_btn.setEnabled(True),
                self.train_cancel_btn.setEnabled(False),
            ))

        threading.Thread(target=_do, daemon=True).start()

    def _cancel_training(self):
        self.trainer.cancel()

    def _export_training_data(self):
        """导出训练数据集为ZIP"""
        d = self.train_dir_edit.text().strip()
        if not d:
            QMessageBox.warning(self, "提示", "请先选择训练图像目录"); return
        p, _ = QFileDialog.getSaveFileName(self, "导出训练数据", f"training_data_{datetime.now().strftime('%Y%m%d')}.zip", "ZIP (*.zip)")
        if not p:
            return
        self.train_thinking.clear()

        def _do():
            from core.local_engine import ThinkingLogger
            from core.trainer import export_training_data
            thinking = ThinkingLogger(lambda e: self.bridge.thinking_signal.emit(e))
            ok = export_training_data(d, p, thinking)
            self.bridge.status_signal.emit(f"训练数据已导出: {p}" if ok else "导出失败")

        threading.Thread(target=_do, daemon=True).start()

    def _import_training_data(self):
        """从ZIP导入训练数据"""
        p, _ = QFileDialog.getOpenFileName(self, "导入训练数据", "", "ZIP (*.zip)")
        if not p:
            return
        d = QFileDialog.getExistingDirectory(self, "选择解压目标目录")
        if not d:
            return
        self.train_thinking.clear()

        def _do():
            from core.local_engine import ThinkingLogger
            from core.trainer import import_training_data
            thinking = ThinkingLogger(lambda e: self.bridge.thinking_signal.emit(e))
            ok = import_training_data(p, d, thinking)
            if ok:
                self.train_dir_edit.setText(d)
                self.bridge.status_signal.emit(f"训练数据已导入到: {d}")
            else:
                self.bridge.status_signal.emit("导入失败")

        threading.Thread(target=_do, daemon=True).start()

    # ==================== 文件对话框 ====================
    def _browse_ref_image(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择参考图像", "", "图像 (*.png *.jpg *.jpeg *.bmp *.webp)")
        if p: self.ref_path_edit.setText(p)

    def _browse_lora(self):
        p, _ = QFileDialog.getOpenFileName(self, "选择LoRA权重", "", "模型 (*.safetensors *.pt *.bin);;所有 (*)")
        if p: self.lora_path_edit.setText(p)

    def _browse_train_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择训练图像目录")
        if d: self.train_dir_edit.setText(d)

    def _browse_train_output(self):
        d = QFileDialog.getExistingDirectory(self, "选择输出目录")
        if d: self.train_output_edit.setText(d)

    def _browse_output_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择默认保存目录")
        if d: self.output_dir_edit.setText(d)

    # ==================== 保存图像 ====================
    def _save_images(self):
        idx = self.tabs.currentIndex()
        pil = self.preview.pil_images if idx == 0 else self.api_preview.pil_images if idx == 1 else []
        if not pil:
            QMessageBox.information(self, "提示", "没有可保存的图像"); return
        p, _ = QFileDialog.getSaveFileName(self, "保存图像", f"product_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", "PNG (*.png);;JPEG (*.jpg);;WebP (*.webp)")
        if p:
            pil[0].save(p); self.bridge.status_signal.emit(f"图像已保存: {p}")

    def _save_all_images(self):
        idx = self.tabs.currentIndex()
        pil = self.preview.pil_images if idx == 0 else self.api_preview.pil_images if idx == 1 else []
        if not pil:
            QMessageBox.information(self, "提示", "没有可保存的图像"); return
        d = QFileDialog.getExistingDirectory(self, "选择保存目录")
        if d:
            fmt = self.format_combo.currentText().lower() if hasattr(self, "format_combo") else "png"
            for i, img in enumerate(pil):
                img.save(os.path.join(d, f"product_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{i+1}.{fmt}"))
            self.bridge.status_signal.emit(f"已保存 {len(pil)} 张图像")

    # ==================== 配置 ====================
    def _load_config(self):
        try:
            if self.config_path.exists():
                with open(self.config_path, "r", encoding="utf-8") as f:
                    self.config = json.load(f)
        except Exception:
            self.config = {}

    def _save_config(self):
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(self.config, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _save_all_settings(self):
        self.config["default_width"] = self.default_width.value()
        self.config["default_height"] = self.default_height.value()
        self.config["default_steps"] = self.default_steps.value()
        self.config["default_guidance"] = self.default_guidance.value()
        self.config["output_dir"] = self.output_dir_edit.text()
        self.config["format"] = self.format_combo.currentText()
        # 模型目录
        model_path = self.model_dir_edit.text().strip()
        if model_path:
            set_model_dir(model_path)
            self.config["model_dir"] = model_path
        self._save_config()
        QMessageBox.information(self, "提示", "设置已保存")

    def _save_ui_state(self):
        """自动保存所有UI控件状态，下次启动自动恢复"""
        state = {}
        # 图像生成页
        state["gen_prompt"] = self.prompt_edit.toPlainText()
        state["gen_neg_prompt"] = self.neg_prompt_edit.toPlainText()
        state["gen_width"] = self.width_spin.value()
        state["gen_height"] = self.height_spin.value()
        state["gen_steps"] = self.steps_spin.value()
        state["gen_guidance"] = self.guidance_spin.value()
        state["gen_seed"] = self.seed_spin.value()
        state["gen_num"] = self.num_spin.value()
        state["gen_model_idx"] = self.model_combo.currentIndex()
        state["gen_ref_path"] = self.ref_path_edit.text()
        state["gen_lora_path"] = self.lora_path_edit.text()
        # API页
        state["api_provider_idx"] = self.api_provider_combo.currentIndex()
        state["api_prompt"] = self.api_prompt_edit.toPlainText()
        # 训练页
        state["train_dir"] = self.train_dir_edit.text()
        state["train_prompt"] = self.train_prompt_edit.toPlainText()
        state["train_model_idx"] = self.train_model_combo.currentIndex()
        state["train_epochs"] = self.epochs_spin.value()
        state["train_lr"] = self.lr_spin.value()
        state["train_rank"] = self.rank_spin.value()
        state["train_alpha"] = self.alpha_spin.value()
        state["train_res"] = self.train_res_spin.value()
        state["train_save_steps"] = self.save_steps_spin.value()
        state["train_output"] = self.train_output_edit.text()
        state["train_ai_assist"] = self.ai_assist_check.isChecked()
        state["train_ai_idx"] = self.train_ai_combo.currentIndex()
        # 高级训练参数
        state["train_cpu_threads"] = self.cpu_threads_spin.value()
        state["train_grad_accum"] = self.grad_accum_spin.value()
        state["train_grad_ckpt"] = self.grad_ckpt_check.isChecked()
        state["train_xformers"] = self.xformers_check.isChecked()
        state["train_grad_norm"] = self.grad_norm_spin.value()
        # 视频页
        state["video_prompt"] = self.video_prompt_edit.toPlainText()
        state["video_frames"] = self.video_frames_spin.value()
        state["video_fps"] = self.video_fps_spin.value()
        state["video_w"] = self.video_w_spin.value()
        state["video_h"] = self.video_h_spin.value()
        state["video_steps"] = self.video_steps_spin.value()
        state["video_guidance"] = self.video_guidance_spin.value()
        # 设置页
        state["output_dir"] = self.output_dir_edit.text()
        state["format_idx"] = self.format_combo.currentIndex()
        state["default_width"] = self.default_width.value()
        state["default_height"] = self.default_height.value()
        state["default_steps"] = self.default_steps.value()
        state["default_guidance"] = self.default_guidance.value()
        # 当前标签页
        state["current_tab"] = self.tabs.currentIndex()

        self.config["ui_state"] = state
        self._save_config()

    def _restore_ui_state(self):
        """从配置恢复上次UI状态"""
        state = self.config.get("ui_state", {})
        if not state:
            return
        try:
            # 图像生成页
            if state.get("gen_prompt"):
                self.prompt_edit.setPlainText(state["gen_prompt"])
            if state.get("gen_neg_prompt"):
                self.neg_prompt_edit.setPlainText(state["gen_neg_prompt"])
            if "gen_width" in state:
                self.width_spin.setValue(state["gen_width"])
            if "gen_height" in state:
                self.height_spin.setValue(state["gen_height"])
            if "gen_steps" in state:
                self.steps_spin.setValue(state["gen_steps"])
            if "gen_guidance" in state:
                self.guidance_spin.setValue(state["gen_guidance"])
            if "gen_seed" in state:
                self.seed_spin.setValue(state["gen_seed"])
            if "gen_num" in state:
                self.num_spin.setValue(state["gen_num"])
            if "gen_model_idx" in state and state["gen_model_idx"] < self.model_combo.count():
                self.model_combo.setCurrentIndex(state["gen_model_idx"])
            if state.get("gen_ref_path"):
                self.ref_path_edit.setText(state["gen_ref_path"])
            if state.get("gen_lora_path"):
                self.lora_path_edit.setText(state["gen_lora_path"])
            # API页
            if "api_provider_idx" in state and state["api_provider_idx"] < self.api_provider_combo.count():
                self.api_provider_combo.setCurrentIndex(state["api_provider_idx"])
            if state.get("api_prompt"):
                self.api_prompt_edit.setPlainText(state["api_prompt"])
            # 训练页
            if state.get("train_dir"):
                self.train_dir_edit.setText(state["train_dir"])
            if state.get("train_prompt"):
                self.train_prompt_edit.setPlainText(state["train_prompt"])
            if "train_model_idx" in state and state["train_model_idx"] < self.train_model_combo.count():
                self.train_model_combo.setCurrentIndex(state["train_model_idx"])
            if "train_epochs" in state:
                self.epochs_spin.setValue(state["train_epochs"])
            if "train_lr" in state:
                self.lr_spin.setValue(state["train_lr"])
            if "train_rank" in state:
                self.rank_spin.setValue(state["train_rank"])
            if "train_alpha" in state:
                self.alpha_spin.setValue(state["train_alpha"])
            if "train_res" in state:
                self.train_res_spin.setValue(state["train_res"])
            if "train_save_steps" in state:
                self.save_steps_spin.setValue(state["train_save_steps"])
            if state.get("train_output"):
                self.train_output_edit.setText(state["train_output"])
            if "train_ai_assist" in state:
                self.ai_assist_check.setChecked(state["train_ai_assist"])
            if "train_ai_idx" in state and state["train_ai_idx"] < self.train_ai_combo.count():
                self.train_ai_combo.setCurrentIndex(state["train_ai_idx"])
            # 高级训练参数
            if "train_cpu_threads" in state:
                self.cpu_threads_spin.setValue(state["train_cpu_threads"])
            if "train_grad_accum" in state:
                self.grad_accum_spin.setValue(state["train_grad_accum"])
            if "train_grad_ckpt" in state:
                self.grad_ckpt_check.setChecked(state["train_grad_ckpt"])
            if "train_xformers" in state:
                self.xformers_check.setChecked(state["train_xformers"])
            if "train_grad_norm" in state:
                self.grad_norm_spin.setValue(state["train_grad_norm"])
            # 视频页
            if state.get("video_prompt"):
                self.video_prompt_edit.setPlainText(state["video_prompt"])
            if "video_frames" in state:
                self.video_frames_spin.setValue(state["video_frames"])
            if "video_fps" in state:
                self.video_fps_spin.setValue(state["video_fps"])
            if "video_w" in state:
                self.video_w_spin.setValue(state["video_w"])
            if "video_h" in state:
                self.video_h_spin.setValue(state["video_h"])
            if "video_steps" in state:
                self.video_steps_spin.setValue(state["video_steps"])
            if "video_guidance" in state:
                self.video_guidance_spin.setValue(state["video_guidance"])
            # 设置页
            if state.get("output_dir"):
                self.output_dir_edit.setText(state["output_dir"])
            if "format_idx" in state and state["format_idx"] < self.format_combo.count():
                self.format_combo.setCurrentIndex(state["format_idx"])
            if "default_width" in state:
                self.default_width.setValue(state["default_width"])
            if "default_height" in state:
                self.default_height.setValue(state["default_height"])
            if "default_steps" in state:
                self.default_steps.setValue(state["default_steps"])
            if "default_guidance" in state:
                self.default_guidance.setValue(state["default_guidance"])
            # 标签页
            if "current_tab" in state and state["current_tab"] < self.tabs.count():
                self.tabs.setCurrentIndex(state["current_tab"])
        except Exception:
            pass  # 恢复失败时静默忽略

    def closeEvent(self, event):
        """窗口关闭时自动保存UI状态"""
        try:
            self._save_ui_state()
        except Exception:
            pass
        event.accept()

    # ==================== AI 智能诊断 ====================
    def _auto_diagnose(self, error_msg, context=""):
        """自动诊断错误并显示结果"""
        # 尝试从已配置的API获取诊断
        diag_provider = self._get_diagnostics_provider()
        if diag_provider:
            self.diagnostics.set_api_provider(diag_provider)

        def _do_diagnose():
            result = self.diagnostics.diagnose_error(error_msg, context)
            QTimer.singleShot(0, lambda: self._show_diagnosis_dialog(error_msg, result))

        threading.Thread(target=_do_diagnose, daemon=True).start()

    def _get_diagnostics_provider(self):
        """获取可用的AI API提供商用于诊断"""
        # 优先使用训练页配置的API
        if self.ai_assist_check.isChecked():
            provider = self._get_train_ai_provider()
            if provider:
                return provider
        # 回退到API页配置
        api_key = self.api_key_edit.text().strip()
        if api_key:
            key = self.api_provider_combo.currentData()
            url = self.api_url_edit.text().strip()
            cls = self.api_providers.get(key)
            if cls and hasattr(cls, 'supports_chat') and cls.supports_chat:
                return cls(api_key=api_key, base_url=url)
        return None

    def _show_diagnosis_dialog(self, error_msg, diagnosis):
        """显示AI诊断结果对话框"""
        dlg = QMessageBox(self)
        dlg.setWindowTitle("AI 智能诊断")
        dlg.setIcon(QMessageBox.Information)
        dlg.setText(f"<b>检测到错误:</b><br>{error_msg[:200]}")
        dlg.setDetailedText(diagnosis)

        # 使用自定义大尺寸
        dlg.setStyleSheet("QLabel{min-width: 500px;}")
        dlg.setInformativeText(
            "以下是AI诊断结果 (点击 '显示详细信息' 查看):\n\n"
            + diagnosis[:300] + ("..." if len(diagnosis) > 300 else "")
        )
        dlg.exec()

    def _open_diagnostics_panel(self):
        """打开诊断历史面板"""
        dlg = _DiagnosticsDialog(self.diagnostics, self)
        dlg.exec()

    def _show_about(self):
        QMessageBox.about(self, "关于",
            "<h2>AI 智能产品图生成器 v3.3</h2>"
            "<p>集成本地AI模型与在线API的产品图像/视频生成工具</p>"
            "<h3>功能:</h3><ul>"
            "<li>本地 Stable Diffusion (CPU/GPU) 多模型支持</li>"
            "<li>导入用户自定义模型 (.safetensors/.ckpt/.pt)</li>"
            "<li>在线API: OpenAI/DeepSeek/Grok/小米MiMo/智谱</li>"
            "<li>AI视频生成 (文字转视频/图片转视频)</li>"
            "<li>视频学习训练 (AnimateDiff LoRA)</li>"
            "<li>LoRA 微调训练 + 递归子文件夹扫描</li>"
            "<li>外部AI辅助训练 (自动生成图片描述)</li>"
            "<li>AI智能错误诊断 (自动分析修复建议)</li>"
            "<li>内存优化: 梯度检查点/梯度累积/组件释放</li>"
            "<li>自定义模型存储路径</li>"
            "<li>模型下载网站导航 (HuggingFace/Civitai/魔搭等)</li>"
            "<li>AI 思考过程实时展示</li></ul>")

    def customEvent(self, event):
        if isinstance(event, _ModelLoadedEvent):
            if event.success:
                self.model_status.setText(f"已加载: {self.local_engine.current_model} @ {self.local_engine.device}")
                self.model_status.setStyleSheet("color: #27ae60;")
            else:
                self.model_status.setText("加载失败"); self.model_status.setStyleSheet("color: #e74c3c;")
            self.load_model_btn.setEnabled(True)
