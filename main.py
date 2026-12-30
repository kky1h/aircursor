"""Launch AirCursor on Windows."""
import logging


if __name__ == "__main__":
    import argparse
    from multiprocessing import freeze_support

    freeze_support()
    from aircursor.settings import APP_NAME, VERSION

    parser = argparse.ArgumentParser(description=f"{APP_NAME} lets you control the desktop with hand gestures.")
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {VERSION}")
    parser.add_argument("--self-test", action="store_true",
                        help="check bundled resources without accessing the camera or desktop input")
    parser.add_argument("--native-window-drag", action="store_true",
                        help="use Windows touch dragging for Snap Layouts instead of direct movement")
    parser.add_argument("--preview-input", action="store_true",
                        help="preview gestures without sending touch or clicks")
    parser.add_argument("--shell-cursor", action=argparse.BooleanOptionalAction, default=True,
                        help="move the Windows cursor over Start and the touch keyboard while hovering")
    args = parser.parse_args()
    self_test = vars(args).pop("self_test")
    if self_test:
        import os
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PySide6.QtWidgets import QApplication
    from aircursor.app import main
    from aircursor.ui.desktop_window import app_icon, single_instance

    import sys
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AirCursor.Desktop")
    app = QApplication([])
    app.setWindowIcon(app_icon())
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(VERSION)
    if self_test:
        from aircursor.self_test import check_bundle
        check_bundle()
        raise SystemExit(0)
    try:
        server = single_instance()
        if server is not None:
            main(**vars(args), server=server)
    except Exception as error:
        from PySide6.QtWidgets import QMessageBox
        logging.exception("AirCursor stopped")
        QMessageBox.critical(None, APP_NAME, f"AirCursor stopped unexpectedly.\n\n{error}")
        raise SystemExit(1)
