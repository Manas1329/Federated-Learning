"""Start the standalone PySide6 prediction application."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PySide6.QtWidgets import QApplication, QMessageBox

from prediction_app.gui import PredictionWindow


def main() -> int:
    application = QApplication(sys.argv)
    try:
        window = PredictionWindow()
    except (OSError, ValueError, RuntimeError) as exc:
        QMessageBox.critical(None, "Application startup failed", str(exc))
        return 1
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
