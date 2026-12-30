"""Per-user preferences for the desktop application."""
import json
import os
from pathlib import Path
import subprocess
import sys
from dataclasses import dataclass, fields, replace

from aircursor.paths import ROOT

APP_NAME = "AirCursor"
VERSION = "0.1.0"
SETTINGS = Path(os.getenv("APPDATA", Path.home())) / APP_NAME / "settings.json"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"


def startup_command():
    executable = Path(sys.executable)
    if getattr(sys, "frozen", False):
        return subprocess.list2cmdline([str(executable)])
    pythonw = executable.with_name("pythonw.exe")
    return subprocess.list2cmdline([str(pythonw if pythonw.exists() else executable),
                                    str(ROOT / "main.py")])


def startup_enabled():
    if sys.platform != "win32":
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            return winreg.QueryValueEx(key, APP_NAME)[0] == startup_command()
    except OSError:
        return False


def set_startup(enabled):
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, startup_command())
        else:
            try:
                winreg.DeleteValue(key, APP_NAME)
            except FileNotFoundError:
                pass


@dataclass
class Preferences:
    launch: bool = False
    minimized: bool = False
    tray: bool = True
    camera: bool = False
    animate: bool = True
    high_contrast: bool = False
    primary_hand: str = "RIGHT"
    secondary_mode: int = 0
    sensitivity: int = 1
    smoothing: int = 1
    fast: bool = False
    hybrid: bool = True
    precision_assist: bool = True
    directional: bool = False
    auto_lighting: bool = True
    right_click: bool = True
    popup: bool = True
    popup_large: bool = False
    popup_center: tuple[int, int] | None = None

    # Directly constructed preferences stay in memory for previews and tests.
    _path = None

    @classmethod
    def load(cls, path=SETTINGS):
        prefs = cls(launch=startup_enabled())
        prefs._path = path
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return prefs
        if isinstance(values, dict):
            for field in fields(cls):
                name = field.name
                value = values.get(name)
                if name == "launch":
                    continue
                if name == "popup_center":
                    if (isinstance(value, list) and len(value) == 2
                            and all(type(n) is int and abs(n) < 1_000_000 for n in value)):
                        prefs.popup_center = tuple(value)
                elif name == "primary_hand":
                    if value in ("LEFT", "RIGHT"):
                        prefs.primary_hand = value
                elif field.type is bool and type(value) is bool:
                    setattr(prefs, name, value)
                elif field.type is int and type(value) is int and value in range(3):
                    setattr(prefs, name, value)
        return prefs

    def update(self, path=None, **changes):
        updated = replace(self, **changes)
        if updated == self:
            return
        path = path or self._path
        if path is not None and changes.keys() != {"launch"}:
            path.parent.mkdir(parents=True, exist_ok=True)
            data = {f.name: getattr(updated, f.name) for f in fields(self) if f.name != "launch"}
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            temp.replace(path)
        for name, value in changes.items():
            setattr(self, name, value)

    def toggle(self, name, path=None):
        value = not getattr(self, name)
        if name == "launch":
            set_startup(value)
        self.update(path, **{name: value})

    def reset(self):
        self.update(**{f.name: f.default for f in fields(self) if f.name != "launch"})
        if self.launch:
            self.toggle("launch")

    def handle_key(self, key):
        switches = {"m": "hybrid", "a": "precision_assist", "d": "directional",
                    "e": "auto_lighting", "j": "right_click", "b": "popup"}
        if key in switches:
            self.toggle(switches[key])
        elif key in ("l", "r"):
            self.update(primary_hand="LEFT" if key == "l" else "RIGHT")
        elif key in ("n", "f"):
            self.update(fast=key == "f")
        elif len(key) == 1 and key in "123456789":
            group, level = divmod(int(key) - 1, 3)
            self.update(**{("smoothing", "sensitivity", "secondary_mode")[group]: level})
        else:
            return False
        return True
