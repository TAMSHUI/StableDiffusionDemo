# ---------------------------------------------------------------------
# Main Window - Windows 11 Fluent Design inspired UI
# Stable Diffusion NPU Demo Application
# ---------------------------------------------------------------------

import logging
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QSize,
    QThread,
    QTimer,
    Qt,
    Signal,
    Slot,
)
from PySide6.QtGui import QFont, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..pipeline import GenerationConfig, GenerationResult, StableDiffusionPipeline
from ..translator import Translator
from .styles import get_stylesheet

logger = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "model")


# ---------- Worker Threads ----------

class ModelLoadWorker(QThread):
    """Background thread for loading models."""

    progress = Signal(str, float)  # status_text, fraction
    finished = Signal(bool, str)   # success, error_message

    def __init__(self, pipeline):
        super().__init__()
        self._pipeline = pipeline

    def run(self):
        try:
            self._pipeline.load(progress_callback=self._on_progress)
            self.finished.emit(True, "")
        except Exception as e:
            logger.exception("Model loading failed")
            self.finished.emit(False, str(e))

    def _on_progress(self, msg: str, frac: float):
        self.progress.emit(msg, frac)


class GenerationWorker(QThread):
    """Background thread for image generation."""

    step_progress = Signal(int, int, float)  # current, total, step_time_ms
    finished = Signal(object)                # GenerationResult or Exception

    def __init__(self, pipeline, config: GenerationConfig):
        super().__init__()
        self._pipeline = pipeline
        self._config = config

    def run(self):
        try:
            result = self._pipeline.generate(
                self._config,
                step_callback=self._on_step,
            )
            self.finished.emit(result)
        except Exception as e:
            logger.exception("Generation failed")
            self.finished.emit(e)

    def _on_step(self, current: int, total: int, elapsed_ms: float):
        self.step_progress.emit(current, total, elapsed_ms)


# ---------- Custom Widgets ----------

class MetricCard(QFrame):
    """Displays a single performance metric with label."""

    def __init__(self, label: str, value: str = "--", parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setFixedHeight(90)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(2)

        self._value_label = QLabel(value)
        self._value_label.setObjectName("metric")
        self._value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._name_label = QLabel(label)
        self._name_label.setObjectName("metricLabel")
        self._name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        layout.addStretch()
        layout.addWidget(self._value_label)
        layout.addWidget(self._name_label)
        layout.addStretch()

    def set_value(self, value: str):
        self._value_label.setText(value)


class ImagePreview(QLabel):
    """Large image preview with placeholder."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(512, 512)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet(
            "background-color: #1A1A1A; border: 1px solid #333; border-radius: 8px;"
        )
        self._show_placeholder()
        self._current_pixmap: QPixmap | None = None

    def _show_placeholder(self):
        self.setText("🖼️\n\n在此处显示生成的图像\nGenerated image will appear here")
        self.setStyleSheet(
            "background-color: #1A1A1A; border: 1px dashed #444; "
            "border-radius: 8px; color: #666; font-size: 16px;"
        )

    def set_image(self, image: np.ndarray):
        """Display a numpy uint8 HWC RGB image."""
        image = np.ascontiguousarray(image)
        self._image_data = image  # prevent GC of underlying data
        h, w, ch = image.shape
        bytes_per_line = ch * w
        qimage = QImage(image.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        self._current_pixmap = QPixmap.fromImage(qimage)
        self._update_display()
        self.setStyleSheet(
            "background-color: #1A1A1A; border: 1px solid #333; border-radius: 8px;"
        )

    def _update_display(self):
        if self._current_pixmap:
            scaled = self._current_pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            super().setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()

    def get_pixmap(self) -> QPixmap | None:
        return self._current_pixmap


# ---------- Main Window ----------

class MainWindow(QMainWindow):
    """Primary application window with Windows 11 Fluent Design styling."""

    def __init__(self, model_dir: str | None = None):
        super().__init__()
        self._model_dir = model_dir or DEFAULT_MODEL_DIR
        self._pipeline = None
        self._gen_worker: GenerationWorker | None = None
        self._load_worker: ModelLoadWorker | None = None
        self._generation_count = 0
        self._translator: Translator | None = None
        self._translating = False
        self._translate_timer = QTimer(self)
        self._translate_timer.setSingleShot(True)
        self._translate_timer.setInterval(500)
        self._translate_timer.timeout.connect(self._do_translate)

        self._setup_window()
        self._build_ui()
        self._apply_theme("dark")

        # Load translator in background
        self._init_translator()

    def _setup_window(self):
        self.setWindowTitle("Stable Diffusion NPU Demo — Windows 11")
        self.setMinimumSize(1200, 800)
        self.resize(1400, 900)

    def _apply_theme(self, theme: str):
        self.setStyleSheet(get_stylesheet(theme))

    # ---- UI Construction ----

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(24, 16, 24, 8)
        main_layout.setSpacing(16)

        # Title bar area
        main_layout.addLayout(self._build_title_bar())

        # Content area: left panel + right preview
        content_layout = QHBoxLayout()
        content_layout.setSpacing(20)

        # Left panel: controls + metrics
        left_panel = QVBoxLayout()
        left_panel.setSpacing(12)
        left_panel.addLayout(self._build_model_section())
        left_panel.addLayout(self._build_prompt_section())
        left_panel.addLayout(self._build_params_section())
        left_panel.addLayout(self._build_generation_controls())
        left_panel.addWidget(self._build_progress_section())
        left_panel.addStretch()

        left_container = QWidget()
        left_container.setLayout(left_panel)
        left_container.setFixedWidth(420)

        # Right panel: image + metrics
        right_panel = QVBoxLayout()
        right_panel.setSpacing(12)
        right_panel.addWidget(self._build_image_area(), stretch=1)
        right_panel.addLayout(self._build_metrics_bar())

        content_layout.addWidget(left_container)
        content_layout.addLayout(right_panel, stretch=1)

        main_layout.addLayout(content_layout, stretch=1)

        # Status bar
        self._status_bar = QStatusBar()
        self.setStatusBar(self._status_bar)
        self._update_status("就绪。请先加载模型。")

    def _build_title_bar(self) -> QHBoxLayout:
        layout = QHBoxLayout()

        title = QLabel("Stable Diffusion NPU Demo")
        title.setObjectName("title")

        subtitle = QLabel("在 Snapdragon NPU 上运行 AI 文生图")
        subtitle.setObjectName("subtitle")

        self._device_badge = QLabel("CPU")
        self._device_badge.setObjectName("cpu_badge")

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_col.addWidget(title)
        title_col.addWidget(subtitle)

        layout.addLayout(title_col)
        layout.addStretch()
        layout.addWidget(self._device_badge, alignment=Qt.AlignmentFlag.AlignTop)

        return layout

    def _build_model_section(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(8)

        # Row 1: path input + browse
        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        path_label = QLabel("模型目录:")
        path_label.setFixedWidth(65)
        self._model_path_input = QLineEdit(self._model_dir)
        self._model_path_input.setPlaceholderText("模型目录路径...")

        browse_btn = QPushButton("📂 浏览")
        browse_btn.setFixedWidth(70)
        browse_btn.clicked.connect(self._browse_model_dir)

        path_row.addWidget(path_label)
        path_row.addWidget(self._model_path_input, stretch=1)
        path_row.addWidget(browse_btn)

        # Row 2: action buttons
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)

        self._load_btn = QPushButton("⚡ 加载模型")
        self._load_btn.setObjectName("primary")
        self._load_btn.setFixedHeight(36)
        self._load_btn.clicked.connect(self._load_models)

        btn_row.addWidget(self._load_btn, stretch=1)

        layout.addLayout(path_row)
        layout.addLayout(btn_row)

        return layout

    def _build_prompt_section(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(6)

        # Chinese input
        zh_header = QLabel("中文提示词 (自动翻译)")
        zh_header.setObjectName("sectionHeader")

        self._zh_prompt_input = QTextEdit()
        self._zh_prompt_input.setPlaceholderText(
            "请输入中文图像描述...❪← “海边美丽的日落”"
        )
        self._zh_prompt_input.setFixedHeight(60)
        self._zh_prompt_input.textChanged.connect(self._on_zh_text_changed)

        # English input (translated or manually entered)
        en_header = QLabel("English Prompt (发送给 Stable Diffusion)")
        en_header.setObjectName("sectionHeader")

        self._prompt_input = QTextEdit()
        self._prompt_input.setPlaceholderText(
            "English prompt for image generation...\ne.g. A girl taking a walk at sunset"
        )
        self._prompt_input.setFixedHeight(60)
        self._prompt_input.setText("A beautiful sunset over the ocean with golden light")

        layout.addWidget(zh_header)
        layout.addWidget(self._zh_prompt_input)
        layout.addWidget(en_header)
        layout.addWidget(self._prompt_input)

        # Quick prompt buttons (Chinese -> auto translate)
        quick_layout = QHBoxLayout()
        quick_layout.setSpacing(6)
        quick_prompts = [
            ("🌅 日落", "海边美丽的日落，金色的光芒"),
            ("🏔️ 山景", "雄伟的雪山和清澈的湖泊"),
            ("🐱 猫咪", "一只可爱的猫坐在窗台上"),
            ("🌃 城市", "未来城市的夜景，赛博朋克风格"),
        ]
        for label, prompt in quick_prompts:
            btn = QPushButton(label)
            btn.setFixedHeight(28)
            btn.clicked.connect(lambda _, p=prompt: self._set_zh_prompt(p))
            quick_layout.addWidget(btn)

        layout.addLayout(quick_layout)
        return layout

    def _build_params_section(self) -> QGridLayout:
        grid = QGridLayout()
        grid.setSpacing(10)

        # Steps
        grid.addWidget(QLabel("推理步数:"), 0, 0)
        self._steps_spin = QSpinBox()
        self._steps_spin.setRange(1, 50)
        self._steps_spin.setValue(20)
        self._steps_spin.setToolTip("更多步数 = 更高质量，但更慢")
        grid.addWidget(self._steps_spin, 0, 1)

        # Guidance scale
        grid.addWidget(QLabel("引导强度:"), 0, 2)
        self._guidance_spin = QDoubleSpinBox()
        self._guidance_spin.setRange(1.0, 20.0)
        self._guidance_spin.setValue(7.5)
        self._guidance_spin.setSingleStep(0.5)
        self._guidance_spin.setToolTip("更高 = 更贴近提示词")
        grid.addWidget(self._guidance_spin, 0, 3)

        # Seed
        grid.addWidget(QLabel("随机种子:"), 1, 0)
        self._seed_spin = QSpinBox()
        self._seed_spin.setRange(0, 999999)
        self._seed_spin.setValue(47)
        self._seed_spin.setToolTip("相同种子 = 可重复结果")
        grid.addWidget(self._seed_spin, 1, 1)

        # Random seed button
        rand_btn = QPushButton("🎲 随机")
        rand_btn.setFixedHeight(28)
        rand_btn.clicked.connect(
            lambda: self._seed_spin.setValue(int(time.time()) % 999999)
        )
        grid.addWidget(rand_btn, 1, 2, 1, 2)

        return grid

    def _build_generation_controls(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(10)

        self._generate_btn = QPushButton("✨ 生成图像")
        self._generate_btn.setObjectName("primary")
        self._generate_btn.setFixedHeight(44)
        self._generate_btn.setEnabled(False)
        self._generate_btn.clicked.connect(self._start_generation)

        self._save_btn = QPushButton("💾 保存图像")
        self._save_btn.setFixedHeight(44)
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._save_image)

        layout.addWidget(self._generate_btn, stretch=2)
        layout.addWidget(self._save_btn, stretch=1)

        return layout

    def _build_progress_section(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(6)

        self._progress_label = QLabel("等待中...")
        self._progress_label.setObjectName("subtitle")

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_bar.setFixedHeight(4)
        self._progress_bar.setTextVisible(False)

        self._step_detail = QLabel("")
        self._step_detail.setObjectName("metricLabel")

        layout.addWidget(self._progress_label)
        layout.addWidget(self._progress_bar)
        layout.addWidget(self._step_detail)

        return frame

    def _build_image_area(self) -> QFrame:
        frame = QFrame()
        frame.setObjectName("card")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(8, 8, 8, 8)

        self._image_preview = ImagePreview()
        layout.addWidget(self._image_preview)

        return frame

    def _build_metrics_bar(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(10)

        self._metric_total = MetricCard("总耗时")
        self._metric_text_enc = MetricCard("文本编码")
        self._metric_denoise = MetricCard("去噪处理")
        self._metric_vae = MetricCard("VAE 解码")
        self._metric_steps = MetricCard("每步耗时")

        layout.addWidget(self._metric_total)
        layout.addWidget(self._metric_text_enc)
        layout.addWidget(self._metric_denoise)
        layout.addWidget(self._metric_vae)
        layout.addWidget(self._metric_steps)

        return layout

    # ---- Actions ----

    def _init_translator(self):
        """Load translator model in background."""
        try:
            self._translator = Translator()
            self._translator.load()
            logger.info("Translator loaded successfully")
            self._update_status("翻译模型已加载。请加载 SD 模型。")
        except Exception as e:
            logger.warning(f"Translator failed to load: {e}")
            self._translator = None

    def _set_zh_prompt(self, text: str):
        """Set Chinese prompt and trigger translation."""
        self._zh_prompt_input.setText(text)

    @Slot()
    def _on_zh_text_changed(self):
        """Debounced: start timer on Chinese input change."""
        if self._translating or not self._translator:
            return
        self._translate_timer.start()  # Restart 500ms timer

    @Slot()
    def _do_translate(self):
        """Actually translate after debounce delay."""
        if self._translating or not self._translator:
            return

        zh_text = self._zh_prompt_input.toPlainText().strip()
        if not zh_text:
            return

        self._translating = True
        try:
            en_text = self._translator.translate(zh_text)
            if en_text:
                self._prompt_input.setText(en_text)
        except Exception as e:
            logger.warning(f"Translation error: {e}")
        finally:
            self._translating = False

    @Slot()
    def _browse_model_dir(self):
        dir_path = QFileDialog.getExistingDirectory(
            self, "选择模型目录", self._model_dir
        )
        if dir_path:
            self._model_path_input.setText(dir_path)

    @Slot()
    def _load_models(self):
        model_dir = self._model_path_input.text().strip()
        if not model_dir or not Path(model_dir).is_dir():
            QMessageBox.warning(self, "错误", "请指定有效的模型目录路径。")
            return

        self._load_btn.setEnabled(False)
        self._load_btn.setText("加载中...")
        self._progress_bar.setValue(0)

        self._pipeline = StableDiffusionPipeline(model_dir)

        self._load_worker = ModelLoadWorker(self._pipeline)
        self._load_worker.progress.connect(self._on_load_progress)
        self._load_worker.finished.connect(self._on_load_finished)
        self._load_worker.start()

    @Slot(str, float)
    def _on_load_progress(self, msg: str, frac: float):
        self._progress_label.setText(msg)
        self._progress_bar.setValue(int(frac * 100))

    @Slot(bool, str)
    def _on_load_finished(self, success: bool, error: str):
        self._load_btn.setEnabled(True)
        self._load_btn.setText("加载模型")

        if success:
            self._generate_btn.setEnabled(True)
            device = self._pipeline.device_info
            is_npu = hasattr(self._pipeline, 'engine') and self._pipeline.engine.is_npu_available

            if is_npu:
                self._device_badge.setText("NPU")
                self._device_badge.setObjectName("npu_badge")
            else:
                self._device_badge.setText("CPU")
                self._device_badge.setObjectName("cpu_badge")
            # Force style refresh
            self._device_badge.style().unpolish(self._device_badge)
            self._device_badge.style().polish(self._device_badge)

            self._update_status(f"模型加载完成 — 运行设备: {device}")
            self._progress_label.setText("✅ 模型已就绪，可以生成图像")
            self._progress_bar.setValue(100)
        else:
            QMessageBox.critical(self, "模型加载失败", f"错误详情:\n{error}")
            self._update_status("模型加载失败")
            self._progress_label.setText("❌ 加载失败")
            self._progress_bar.setValue(0)

    @Slot()
    def _start_generation(self):
        if not self._pipeline or not self._pipeline.is_loaded:
            return

        prompt = self._prompt_input.toPlainText().strip()
        if not prompt:
            QMessageBox.warning(self, "提示", "请输入提示词。")
            return

        # Disable controls during generation
        self._generate_btn.setEnabled(False)
        self._generate_btn.setText("⏳ 生成中...")
        self._save_btn.setEnabled(False)

        config = GenerationConfig(
            prompt=prompt,
            num_steps=self._steps_spin.value(),
            guidance_scale=self._guidance_spin.value(),
            seed=self._seed_spin.value(),
        )

        self._progress_bar.setValue(0)
        self._progress_label.setText(f"正在生成: \"{prompt[:50]}...\"")
        self._step_detail.setText("")

        self._gen_worker = GenerationWorker(self._pipeline, config)
        self._gen_worker.step_progress.connect(self._on_gen_step)
        self._gen_worker.finished.connect(self._on_gen_finished)
        self._gen_worker.start()

    @Slot(int, int, float)
    def _on_gen_step(self, current: int, total: int, step_ms: float):
        pct = int(current / total * 100)
        self._progress_bar.setValue(pct)
        self._progress_label.setText(f"去噪步骤 {current}/{total}")
        self._step_detail.setText(f"本步耗时: {step_ms:.0f} ms")

    @Slot(object)
    def _on_gen_finished(self, result):
        self._generate_btn.setEnabled(True)
        self._generate_btn.setText("✨ 生成图像")

        if isinstance(result, Exception):
            QMessageBox.critical(self, "生成失败", f"错误:\n{result}")
            self._update_status("生成失败")
            self._progress_label.setText("❌ 生成失败")
            self._progress_bar.setValue(0)
            return

        # Display image
        self._image_preview.set_image(result.image)
        self._save_btn.setEnabled(True)
        self._generation_count += 1

        # Update metrics
        self._metric_total.set_value(f"{result.total_time_ms / 1000:.1f}s")
        self._metric_text_enc.set_value(f"{result.text_encode_time_ms:.0f}ms")
        self._metric_denoise.set_value(f"{result.denoise_time_ms / 1000:.1f}s")
        self._metric_vae.set_value(f"{result.vae_decode_time_ms:.0f}ms")
        avg_step = result.denoise_time_ms / result.steps_completed if result.steps_completed > 0 else 0
        self._metric_steps.set_value(f"{avg_step:.0f}ms")

        self._progress_bar.setValue(100)
        self._progress_label.setText(
            f"✅ 生成完成！总耗时 {result.total_time_ms / 1000:.1f}s "
            f"({result.provider})"
        )
        self._step_detail.setText(
            f"第 {self._generation_count} 张图像 | "
            f"种子: {self._seed_spin.value()}"
        )
        self._update_status(
            f"生成完成 — {result.total_time_ms / 1000:.1f}s | "
            f"设备: {result.provider}"
        )

    @Slot()
    def _save_image(self):
        pixmap = self._image_preview.get_pixmap()
        if pixmap is None:
            return

        output_dir = Path(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))) / "output"
        output_dir.mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = str(output_dir / f"sd_output_{timestamp}.png")

        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存图像", default_name, "PNG (*.png);;JPEG (*.jpg)"
        )
        if file_path:
            pixmap.save(file_path)
            self._update_status(f"图像已保存到: {file_path}")

    def _update_status(self, msg: str):
        self._status_bar.showMessage(msg)

    def closeEvent(self, event):
        if self._gen_worker and self._gen_worker.isRunning():
            self._gen_worker.wait(3000)
        if self._load_worker and self._load_worker.isRunning():
            self._load_worker.wait(3000)
        if self._pipeline and hasattr(self._pipeline, 'engine'):
            self._pipeline.engine.unload_all()
        event.accept()
