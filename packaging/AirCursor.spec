from pathlib import Path
import sys

from PyInstaller.utils.hooks import collect_dynamic_libs
from PyInstaller.utils.win32.versioninfo import (
    FixedFileInfo, StringFileInfo, StringStruct, StringTable,
    VarFileInfo, VarStruct, VSVersionInfo,
)

root = Path(SPECPATH).parent
sys.path.insert(0, str(root))
from aircursor.settings import APP_NAME, VERSION

number = (*map(int, VERSION.split(".")), 0)
version = VSVersionInfo(
    ffi=FixedFileInfo(filevers=number, prodvers=number, fileType=1, OS=0x40004),
    kids=[
        StringFileInfo([StringTable("040904B0", [
            StringStruct("ProductName", APP_NAME),
            StringStruct("FileDescription", "AirCursor hand gesture control"),
            StringStruct("FileVersion", VERSION),
            StringStruct("ProductVersion", VERSION),
            StringStruct("InternalName", APP_NAME),
            StringStruct("OriginalFilename", "AirCursor.exe"),
        ])]),
        VarFileInfo([VarStruct("Translation", [1033, 1200])]),
    ],
)
analysis = Analysis(
    [str(root / "main.py")],
    pathex=[str(root)],
    binaries=collect_dynamic_libs("mediapipe"),
    datas=[(str(root / "assets"), "assets")],
    hiddenimports=["mediapipe.tasks.c"],
    excludes=["tkinter", "PySide6.QtWebEngineWidgets"],
    hooksconfig={"matplotlib": {"backends": ["Agg"]}},
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz, analysis.scripts, [], exclude_binaries=True, name=APP_NAME,
    icon=str(root / "assets" / "icons" / "AirCursor.ico"),
    version=version, console=False, upx=False,
)
bundle = COLLECT(exe, analysis.binaries, analysis.datas, name=APP_NAME, upx=False)
