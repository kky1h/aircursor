"""Package and verify the Windows folder built by PyInstaller."""
from hashlib import file_digest
from importlib.metadata import distributions
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from aircursor.settings import VERSION


def copy_notices(folder):
    licenses = folder / "licenses"
    licenses.mkdir(exist_ok=True)
    shutil.copyfile(Path(sys.base_prefix) / "LICENSE.txt", licenses / "Python.txt")
    for dist in distributions():
        for file in dist.files or ():
            if not file.name.lower().startswith(("license", "notice", "copying")):
                continue
            if not file.parts[0].endswith(".dist-info"):
                continue
            target = licenses / dist.name / Path(*file.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(dist.locate_file(file), target)


def check(exe, cwd):
    env = os.environ.copy()
    windows = Path(os.environ["SYSTEMROOT"])
    env["PATH"] = os.pathsep.join([str(windows / "System32"), str(windows)])
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    subprocess.run([exe, "--self-test"], cwd=cwd, env=env, check=True, timeout=45)


def package():
    folder = ROOT / "dist" / "AirCursor"
    archive = folder.parent / f"AirCursor-{VERSION}-windows-x64.zip"
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError("Use a 64-bit Windows Python environment")
    shutil.copy(ROOT / "packaging" / "Read me.txt", folder)
    shutil.copy(ROOT / "LICENSE", folder)
    copy_notices(folder)
    with TemporaryDirectory(prefix="AirCursor check ") as temp:
        staging = Path(temp)
        check(folder / "AirCursor.exe", staging)
        print("Build self-test passed. Creating ZIP.", flush=True)
        candidate = staging / archive.name
        with ZipFile(candidate, "w", ZIP_DEFLATED, compresslevel=6) as output:
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    output.write(file, file.relative_to(folder.parent))
        with ZipFile(candidate) as bundle:
            bundle.extractall(staging)
        check(staging / "AirCursor" / "AirCursor.exe", staging)
        print("Extracted ZIP self-test passed.", flush=True)
        shutil.copyfile(candidate, archive)
    with archive.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(archive, archive.stat().st_size, digest)


if __name__ == "__main__":
    package()
