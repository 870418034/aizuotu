"""
全局样式表 - 深色科技风格
"""

DARK_STYLE = """
/* ==================== 全局 ==================== */
QMainWindow, QWidget {
    background-color: #1a1a2e;
    color: #e0e0e0;
    font-family: "Microsoft YaHei", "SimHei", "PingFang SC", sans-serif;
    font-size: 13px;
}

/* ==================== 菜单栏 ==================== */
QMenuBar {
    background-color: #16213e;
    color: #e0e0e0;
    border-bottom: 1px solid #0f3460;
    padding: 2px;
}
QMenuBar::item:selected {
    background-color: #0f3460;
    border-radius: 4px;
}
QMenu {
    background-color: #16213e;
    color: #e0e0e0;
    border: 1px solid #0f3460;
}
QMenu::item:selected {
    background-color: #e94560;
}

/* ==================== 标签页 ==================== */
QTabWidget::pane {
    border: 1px solid #0f3460;
    border-radius: 8px;
    background-color: #16213e;
    padding: 5px;
}
QTabBar::tab {
    background-color: #1a1a2e;
    color: #8899aa;
    border: 1px solid #0f3460;
    border-bottom: none;
    padding: 10px 24px;
    margin-right: 2px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    font-size: 14px;
    font-weight: bold;
}
QTabBar::tab:selected {
    background-color: #16213e;
    color: #e94560;
    border-bottom: 2px solid #e94560;
}
QTabBar::tab:hover:!selected {
    background-color: #0f3460;
    color: #e0e0e0;
}

/* ==================== 按钮 ==================== */
QPushButton {
    background-color: #0f3460;
    color: #e0e0e0;
    border: 1px solid #1a5276;
    border-radius: 6px;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: bold;
    min-height: 20px;
}
QPushButton:hover {
    background-color: #1a5276;
    border-color: #e94560;
}
QPushButton:pressed {
    background-color: #e94560;
    color: white;
}
QPushButton:disabled {
    background-color: #2a2a3e;
    color: #555;
    border-color: #333;
}
QPushButton#primaryBtn {
    background-color: #e94560;
    color: white;
    border: none;
    font-size: 15px;
    padding: 12px 32px;
}
QPushButton#primaryBtn:hover {
    background-color: #ff6b81;
}
QPushButton#primaryBtn:pressed {
    background-color: #c0392b;
}
QPushButton#dangerBtn {
    background-color: #c0392b;
    color: white;
    border: none;
}
QPushButton#dangerBtn:hover {
    background-color: #e74c3c;
}

/* ==================== 输入框 ==================== */
QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #0d1b2a;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 13px;
    selection-background-color: #e94560;
}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #e94560;
}
QTextEdit, QPlainTextEdit {
    background-color: #0d1b2a;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    border-radius: 6px;
    padding: 8px;
    font-size: 13px;
    selection-background-color: #e94560;
}
QTextEdit:focus, QPlainTextEdit:focus {
    border-color: #e94560;
}

/* ==================== 下拉框 ==================== */
QComboBox {
    background-color: #0d1b2a;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    border-radius: 6px;
    padding: 8px 12px;
    font-size: 13px;
    min-width: 120px;
}
QComboBox:hover {
    border-color: #e94560;
}
QComboBox::drop-down {
    border: none;
    width: 30px;
}
QComboBox::down-arrow {
    image: none;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid #e94560;
    margin-right: 10px;
}
QComboBox QAbstractItemView {
    background-color: #0d1b2a;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    selection-background-color: #e94560;
}

/* ==================== 滑块 ==================== */
QSlider::groove:horizontal {
    background: #0d1b2a;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #e94560;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #e94560, stop:1 #ff6b81);
    border-radius: 3px;
}

/* ==================== 进度条 ==================== */
QProgressBar {
    background-color: #0d1b2a;
    border: 1px solid #0f3460;
    border-radius: 8px;
    text-align: center;
    color: #e0e0e0;
    font-weight: bold;
    height: 24px;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #e94560, stop:1 #ff6b81);
    border-radius: 7px;
}

/* ==================== 分组框 ==================== */
QGroupBox {
    border: 1px solid #0f3460;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 16px;
    font-weight: bold;
    color: #e94560;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
    color: #e94560;
    font-size: 14px;
}

/* ==================== 标签 ==================== */
QLabel {
    color: #b0b0c0;
    font-size: 13px;
}
QLabel#titleLabel {
    color: #e94560;
    font-size: 18px;
    font-weight: bold;
}
QLabel#subtitleLabel {
    color: #8899aa;
    font-size: 12px;
}
QLabel#statusLabel {
    color: #27ae60;
    font-size: 12px;
}

/* ==================== 滚动区域 ==================== */
QScrollArea {
    border: none;
    background-color: transparent;
}
QScrollBar:vertical {
    background-color: #1a1a2e;
    width: 8px;
    border-radius: 4px;
}
QScrollBar::handle:vertical {
    background-color: #0f3460;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background-color: #e94560;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background-color: #1a1a2e;
    height: 8px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal {
    background-color: #0f3460;
    border-radius: 4px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover {
    background-color: #e94560;
}

/* ==================== 列表/树 ==================== */
QListWidget, QTreeWidget {
    background-color: #0d1b2a;
    color: #e0e0e0;
    border: 1px solid #0f3460;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item:selected, QTreeWidget::item:selected {
    background-color: #e94560;
    color: white;
    border-radius: 4px;
}
QListWidget::item:hover, QTreeWidget::item:hover {
    background-color: #0f3460;
}

/* ==================== 复选框/单选框 ==================== */
QCheckBox, QRadioButton {
    color: #b0b0c0;
    spacing: 8px;
}
QCheckBox::indicator, QRadioButton::indicator {
    width: 18px;
    height: 18px;
}
QCheckBox::indicator:unchecked {
    border: 2px solid #0f3460;
    border-radius: 4px;
    background-color: #0d1b2a;
}
QCheckBox::indicator:checked {
    border: 2px solid #e94560;
    border-radius: 4px;
    background-color: #e94560;
}
QRadioButton::indicator:unchecked {
    border: 2px solid #0f3460;
    border-radius: 9px;
    background-color: #0d1b2a;
}
QRadioButton::indicator:checked {
    border: 2px solid #e94560;
    border-radius: 9px;
    background-color: #e94560;
}

/* ==================== 工具提示 ==================== */
QToolTip {
    background-color: #16213e;
    color: #e0e0e0;
    border: 1px solid #e94560;
    border-radius: 4px;
    padding: 6px;
    font-size: 12px;
}

/* ==================== 状态栏 ==================== */
QStatusBar {
    background-color: #0d1b2a;
    color: #8899aa;
    border-top: 1px solid #0f3460;
}

/* ==================== 分割线 ==================== */
QSplitter::handle {
    background-color: #0f3460;
    width: 2px;
}
QSplitter::handle:hover {
    background-color: #e94560;
}

/* ==================== 思考面板 ==================== */
QTextEdit#thinkingPanel {
    background-color: #0a0e1a;
    color: #7fdbca;
    font-family: "Consolas", "Microsoft YaHei", monospace;
    font-size: 12px;
    border: 1px solid #1a3a4a;
    border-radius: 8px;
}
"""
