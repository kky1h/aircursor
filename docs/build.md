# Running AirCursor from source

I use 64-bit Python 3.13 on Windows. From the project folder, run these
commands in PowerShell the first time you set it up.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To start the app, run `.\.venv\Scripts\python.exe .\main.py`. Add
`--preview-input` if you want to try gestures without sending clicks or
touch input to Windows.

Keep the `assets` folder beside `main.py`. It contains the tracking model,
hand meshes and icons. The portable build and source version share settings
in `%APPDATA%\AirCursor\settings.json`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest -q
```

## Building the Windows ZIP

Use a separate environment for PyInstaller so it only picks up the packages
needed for the build.

```powershell
py -3.13 -m venv .venv-build
.\.venv-build\Scripts\python.exe -m pip install -r packaging\requirements.txt
.\.venv-build\Scripts\python.exe -m PyInstaller packaging\AirCursor.spec
.\.venv-build\Scripts\python.exe tools\package_portable.py
```

The packaging script checks the app before and after extracting the ZIP.
It runs offscreen and leaves the webcam off. You'll find the ZIP and its
SHA-256 checksum in `dist`.
