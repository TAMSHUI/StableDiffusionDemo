# ---------------------------------------------------------------------
# Windows 11 Fluent Design Style Theme
# Mica / Acrylic inspired dark and light themes for PySide6
# ---------------------------------------------------------------------

# Windows 11 Fluent Design color palette
COLORS = {
    "dark": {
        "bg_primary": "#202020",
        "bg_secondary": "#2D2D2D",
        "bg_tertiary": "#383838",
        "bg_card": "#2D2D2D",
        "bg_input": "#1F1F1F",
        "accent": "#60CDFF",
        "accent_hover": "#98D6FF",
        "accent_pressed": "#40B4E5",
        "text_primary": "#FFFFFF",
        "text_secondary": "#C5C5C5",
        "text_tertiary": "#9A9A9A",
        "text_disabled": "#5C5C5C",
        "border": "#404040",
        "border_strong": "#5C5C5C",
        "success": "#6CCB5F",
        "warning": "#FCE100",
        "error": "#FF4C4C",
        "progress_bg": "#404040",
        "shadow": "rgba(0,0,0,0.26)",
    },
    "light": {
        "bg_primary": "#F3F3F3",
        "bg_secondary": "#FFFFFF",
        "bg_tertiary": "#F9F9F9",
        "bg_card": "#FFFFFF",
        "bg_input": "#FFFFFF",
        "accent": "#005FB8",
        "accent_hover": "#0078D4",
        "accent_pressed": "#004578",
        "text_primary": "#1A1A1A",
        "text_secondary": "#616161",
        "text_tertiary": "#8B8B8B",
        "text_disabled": "#BFBFBF",
        "border": "#E0E0E0",
        "border_strong": "#C4C4C4",
        "success": "#0F7B0F",
        "warning": "#9D5D00",
        "error": "#C42B1C",
        "progress_bg": "#E0E0E0",
        "shadow": "rgba(0,0,0,0.06)",
    },
}


def get_stylesheet(theme: str = "dark") -> str:
    """Generate Windows 11 Fluent Design inspired stylesheet."""
    c = COLORS[theme]
    return f"""
    /* ===== Global ===== */
    QMainWindow {{
        background-color: {c['bg_primary']};
    }}
    QWidget {{
        color: {c['text_primary']};
        font-family: "Segoe UI Variable", "Segoe UI", sans-serif;
        font-size: 14px;
    }}

    /* ===== Cards / Frames ===== */
    QFrame#card {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        padding: 16px;
    }}

    /* ===== Labels ===== */
    QLabel {{
        background: transparent;
        border: none;
        padding: 0px;
    }}
    QLabel#title {{
        font-size: 28px;
        font-weight: 600;
        color: {c['text_primary']};
    }}
    QLabel#subtitle {{
        font-size: 14px;
        color: {c['text_secondary']};
    }}
    QLabel#sectionHeader {{
        font-size: 16px;
        font-weight: 600;
        color: {c['text_primary']};
    }}
    QLabel#metric {{
        font-size: 24px;
        font-weight: 700;
        color: {c['accent']};
    }}
    QLabel#metricLabel {{
        font-size: 12px;
        color: {c['text_tertiary']};
    }}
    QLabel#statusBar {{
        font-size: 12px;
        color: {c['text_secondary']};
        padding: 4px 8px;
    }}
    QLabel#npu_badge {{
        background-color: {c['accent']};
        color: {"#000000" if theme == "dark" else "#FFFFFF"};
        font-size: 11px;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 4px;
    }}
    QLabel#cpu_badge {{
        background-color: {c['text_tertiary']};
        color: {"#000000" if theme == "dark" else "#FFFFFF"};
        font-size: 11px;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 4px;
    }}

    /* ===== Text Input ===== */
    QLineEdit, QTextEdit {{
        background-color: {c['bg_input']};
        border: 1px solid {c['border']};
        border-bottom: 2px solid {c['border_strong']};
        border-radius: 4px;
        padding: 8px 12px;
        font-size: 14px;
        color: {c['text_primary']};
        selection-background-color: {c['accent']};
    }}
    QLineEdit:focus, QTextEdit:focus {{
        border-bottom: 2px solid {c['accent']};
    }}

    /* ===== Buttons ===== */
    QPushButton {{
        background-color: {c['bg_tertiary']};
        border: 1px solid {c['border']};
        border-radius: 4px;
        padding: 8px 20px;
        font-size: 14px;
        font-weight: 600;
        color: {c['text_primary']};
        min-height: 32px;
    }}
    QPushButton:hover {{
        background-color: {c['border']};
    }}
    QPushButton:pressed {{
        background-color: {c['border_strong']};
    }}
    QPushButton:disabled {{
        color: {c['text_disabled']};
        background-color: {c['bg_secondary']};
        border-color: {c['bg_secondary']};
    }}

    QPushButton#primary {{
        background-color: {c['accent']};
        color: {"#000000" if theme == "dark" else "#FFFFFF"};
        border: none;
    }}
    QPushButton#primary:hover {{
        background-color: {c['accent_hover']};
    }}
    QPushButton#primary:pressed {{
        background-color: {c['accent_pressed']};
    }}
    QPushButton#primary:disabled {{
        background-color: {c['text_disabled']};
        color: {c['bg_primary']};
    }}

    /* ===== SpinBox ===== */
    QSpinBox, QDoubleSpinBox {{
        background-color: {c['bg_input']};
        border: 1px solid {c['border']};
        border-bottom: 2px solid {c['border_strong']};
        border-radius: 4px;
        padding: 6px 10px;
        font-size: 14px;
        color: {c['text_primary']};
    }}
    QSpinBox:focus, QDoubleSpinBox:focus {{
        border-bottom: 2px solid {c['accent']};
    }}
    QSpinBox::up-button, QSpinBox::down-button,
    QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
        background-color: {c['bg_tertiary']};
        border: none;
        width: 20px;
    }}

    /* ===== Progress Bar ===== */
    QProgressBar {{
        background-color: {c['progress_bg']};
        border: none;
        border-radius: 2px;
        height: 4px;
        text-align: center;
        font-size: 0px;
    }}
    QProgressBar::chunk {{
        background-color: {c['accent']};
        border-radius: 2px;
    }}

    /* ===== Scroll Area ===== */
    QScrollArea {{
        border: none;
        background: transparent;
    }}
    QScrollBar:vertical {{
        background-color: transparent;
        width: 6px;
        margin: 0;
    }}
    QScrollBar::handle:vertical {{
        background-color: {c['border_strong']};
        border-radius: 3px;
        min-height: 30px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}

    /* ===== ComboBox ===== */
    QComboBox {{
        background-color: {c['bg_input']};
        border: 1px solid {c['border']};
        border-radius: 4px;
        padding: 6px 10px;
        font-size: 14px;
        color: {c['text_primary']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 24px;
    }}

    /* ===== Slider ===== */
    QSlider::groove:horizontal {{
        background: {c['progress_bg']};
        height: 4px;
        border-radius: 2px;
    }}
    QSlider::handle:horizontal {{
        background: {c['accent']};
        width: 20px;
        height: 20px;
        margin: -8px 0;
        border-radius: 10px;
    }}
    QSlider::sub-page:horizontal {{
        background: {c['accent']};
        border-radius: 2px;
    }}

    /* ===== Group Box ===== */
    QGroupBox {{
        background-color: {c['bg_card']};
        border: 1px solid {c['border']};
        border-radius: 8px;
        margin-top: 12px;
        padding: 16px;
        padding-top: 28px;
        font-size: 14px;
        font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        padding: 4px 12px;
        color: {c['text_primary']};
    }}

    /* ===== Tab Widget ===== */
    QTabWidget::pane {{
        border: 1px solid {c['border']};
        border-radius: 4px;
        background-color: {c['bg_card']};
    }}
    QTabBar::tab {{
        background-color: transparent;
        padding: 8px 16px;
        font-size: 13px;
        color: {c['text_secondary']};
        border-bottom: 2px solid transparent;
    }}
    QTabBar::tab:selected {{
        color: {c['text_primary']};
        border-bottom: 2px solid {c['accent']};
    }}
    QTabBar::tab:hover {{
        color: {c['text_primary']};
    }}

    /* ===== Tooltip ===== */
    QToolTip {{
        background-color: {c['bg_secondary']};
        color: {c['text_primary']};
        border: 1px solid {c['border']};
        border-radius: 4px;
        padding: 6px 10px;
        font-size: 12px;
    }}
    """
