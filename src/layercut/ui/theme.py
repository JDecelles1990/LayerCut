"""Dark-mode stylesheet and timecode formatting helpers."""

from __future__ import annotations

DARK_STYLESHEET = """
QMainWindow, QDialog {
    background-color: #121418;
    color: #e5e7eb;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

QMenuBar {
    background-color: #181b21;
    color: #e5e7eb;
    border-bottom: 1px solid #262b36;
    padding: 2px 6px;
}

QMenuBar::item {
    background: transparent;
    padding: 4px 10px;
    border-radius: 4px;
}

QMenuBar::item:selected {
    background-color: #262c38;
}

QMenu {
    background-color: #1a1d24;
    color: #e5e7eb;
    border: 1px solid #2d333f;
    padding: 4px;
}

QMenu::item {
    padding: 6px 24px 6px 12px;
    border-radius: 4px;
}

QMenu::item:selected {
    background-color: #2563eb;
    color: #ffffff;
}

QToolBar {
    background-color: #161920;
    border-bottom: 1px solid #262b36;
    spacing: 6px;
    padding: 4px 8px;
}

QSplitter::handle {
    background-color: #222630;
}

QSplitter::handle:hover {
    background-color: #3b82f6;
}

QFrame#panelCard, QWidget#panelCard {
    background-color: #181b22;
    border: 1px solid #262b36;
    border-radius: 6px;
}

QLabel#panelTitle {
    color: #cbd5e1;
    font-weight: 600;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.6px;
}

QLabel#timecodeLabel {
    font-family: "Cascadia Mono", "Consolas", "Courier New", monospace;
    font-size: 13px;
    font-weight: 600;
    color: #f8fafc;
    background-color: #101217;
    border: 1px solid #2a303c;
    border-radius: 4px;
    padding: 3px 10px;
}

QLabel#badgeLabel {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
    font-weight: 600;
    color: #93c5fd;
    background-color: #172554;
    border: 1px solid #1e3a8a;
    border-radius: 4px;
    padding: 2px 8px;
}

QPushButton {
    background-color: #232832;
    color: #e5e7eb;
    border: 1px solid #313846;
    border-radius: 4px;
    padding: 5px 10px;
    font-weight: 500;
}

QPushButton:hover {
    background-color: #2d3340;
    border-color: #4b5563;
}

QPushButton:pressed {
    background-color: #1d222b;
}

QPushButton:checked {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
}

QPushButton:disabled {
    background-color: #1a1d24;
    color: #6b7280;
    border-color: #242934;
}

QPushButton#primaryButton {
    background-color: #2563eb;
    border-color: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#primaryButton:hover {
    background-color: #3b82f6;
}

QPushButton#pinActionButton {
    background-color: #b45309;
    border: 1px solid #f59e0b;
    color: #fefce8;
    font-weight: 600;
}

QPushButton#pinActionButton:hover {
    background-color: #d97706;
    border-color: #fbbf24;
}

QPushButton#pinActionButton:pressed {
    background-color: #92400e;
}

QPushButton#pinActionButton:disabled {
    background-color: #1a1d24;
    color: #6b7280;
    border-color: #242934;
}

QPushButton#dangerSubtleButton {
    background-color: #2a1c22;
    border: 1px solid #7f1d1d;
    color: #fca5a5;
}

QPushButton#dangerSubtleButton:hover {
    background-color: #3f1d28;
}

QPushButton#dangerSubtleButton:disabled {
    background-color: #1a1d24;
    color: #6b7280;
    border-color: #242934;
}

QFrame#pinsCard {
    background-color: #131720;
    border: 1px solid #3b4252;
    border-radius: 6px;
}

QLabel#pinBadgeLabel {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
    font-weight: 600;
    color: #fde68a;
    background-color: #451a03;
    border: 1px solid #92400e;
    border-radius: 4px;
    padding: 2px 8px;
}

QFrame#aiCard {
    background-color: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 6px;
}

QLabel#aiProviderBadge {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 10px;
    font-weight: 600;
    color: #67e8f9;
    background-color: #083344;
    border: 1px solid #155e75;
    border-radius: 4px;
    padding: 2px 6px;
}

QPushButton#aiActionButton {
    background-color: #0e7490;
    border: 1px solid #06b6d4;
    color: #ecfeff;
    font-weight: 600;
}

QPushButton#aiActionButton:hover {
    background-color: #0891b2;
    border-color: #22d3ee;
}

QPushButton#aiActionButton:pressed {
    background-color: #155e75;
}

QPushButton#aiActionButton:disabled {
    background-color: #1a1d24;
    color: #6b7280;
    border-color: #242934;
}

QFrame#trackCard, QFrame#colorCard, QFrame#fxCard, QFrame#beatCard, QFrame#speedCard {
    background-color: #111827;
    border: 1px solid #334155;
    border-radius: 6px;
}

QLabel#speedBadgeLabel {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 10px;
    font-weight: 600;
    color: #bae6fd;
    background-color: #0c4a6e;
    border: 1px solid #0284c7;
    border-radius: 4px;
    padding: 2px 6px;
}

QFrame#beatCard {
    border: 1px solid #831843;
}

QLabel#beatBadgeLabel {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 10px;
    font-weight: 600;
    color: #fbcfe8;
    background-color: #500724;
    border: 1px solid #9d174d;
    border-radius: 4px;
    padding: 2px 6px;
}

QPushButton#beatActionButton {
    background-color: #be185d;
    border: 1px solid #ec4899;
    color: #fdf2f8;
    font-weight: 600;
}

QPushButton#beatActionButton:hover {
    background-color: #db2777;
    border-color: #f472b6;
}

QPushButton#beatActionButton:pressed {
    background-color: #9d174d;
}

QPushButton#beatActionButton:disabled {
    background-color: #1a1d24;
    color: #6b7280;
    border-color: #242934;
}

QPushButton#trackActionButton {
    background-color: #1d4ed8;
    border: 1px solid #3b82f6;
    color: #eff6ff;
    font-weight: 600;
}

QPushButton#trackActionButton:hover {
    background-color: #2563eb;
    border-color: #60a5fa;
}

QPushButton#trackActionButton:checked {
    background-color: #0e7490;
    border-color: #22d3ee;
    color: #ecfeff;
}

QPushButton#trackActionButton:disabled {
    background-color: #1a1d24;
    color: #6b7280;
    border-color: #242934;
}

QScrollArea#inspectorScroll, QWidget#inspectorScrollContent {
    background: transparent;
    border: none;
}

QLineEdit, QPlainTextEdit, QComboBox, QDoubleSpinBox, QSpinBox {
    background-color: #111318;
    color: #f1f5f9;
    border: 1px solid #2d333f;
    border-radius: 4px;
    padding: 4px 6px;
    selection-background-color: #3b82f6;
}

QLineEdit:focus, QPlainTextEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {
    border-color: #3b82f6;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QListWidget {
    background-color: #13161c;
    border: 1px solid #252a35;
    border-radius: 4px;
    outline: none;
    padding: 4px;
}

QListWidget::item {
    background-color: #1c2029;
    border: 1px solid #282e3b;
    border-radius: 5px;
    padding: 6px 8px;
    margin-bottom: 4px;
}

QListWidget::item:selected {
    background-color: #1e2f4d;
    border: 1px solid #3b82f6;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #282e3a;
    border-radius: 2px;
}

QSlider::sub-page:horizontal {
    background: #3b82f6;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #f8fafc;
    border: 1px solid #3b82f6;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}

QProgressBar {
    background-color: #111318;
    border: 1px solid #2d333f;
    border-radius: 4px;
    text-align: center;
    color: #f8fafc;
    height: 18px;
}

QProgressBar::chunk {
    background-color: #3b82f6;
    border-radius: 3px;
}

QCheckBox {
    spacing: 6px;
    color: #e5e7eb;
}

QStatusBar {
    background-color: #161920;
    color: #94a3b8;
    border-top: 1px solid #262b36;
}
"""


def format_timecode(seconds: float, fps: int) -> str:
    """Format seconds as HH:MM:SS:FF using integer frame rounding."""
    safe_fps = max(1, int(fps))
    total_frames = max(0, int(round(max(0.0, float(seconds)) * safe_fps)))
    ff = total_frames % safe_fps
    total_sec = total_frames // safe_fps
    ss = total_sec % 60
    mm = (total_sec // 60) % 60
    hh = total_sec // 3600
    return f"{hh:02d}:{mm:02d}:{ss:02d}:{ff:02d}"
