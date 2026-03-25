# ---------------------------------------------------------------------
# Stable Diffusion NPU Demo - Application Entry Point
# Windows 11 Native Demo for Qualcomm Snapdragon NPU
# ---------------------------------------------------------------------

import argparse
import logging
import sys
import os

# Enable high-DPI scaling for Windows 11
os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def setup_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Stable Diffusion NPU Demo — Windows 11 Native Application",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Path to directory containing ONNX model files",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Start in demo mode (no model files needed)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)
    logger.info("Starting Stable Diffusion NPU Demo...")

    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QFont

    app = QApplication(sys.argv)
    app.setApplicationName("Stable Diffusion NPU Demo")
    app.setOrganizationName("NPU Demo")
    app.setStyle("Fusion")

    font = QFont("Segoe UI Variable", 10)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)

    from app.ui.main_window import MainWindow
    window = MainWindow(model_dir=args.model_dir, demo_mode=args.demo)
    window.show()

    logger.info("Application window displayed.")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
