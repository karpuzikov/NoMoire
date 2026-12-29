"""Where the program keeps what is its own: packages, logs and settings. Never beside the scans."""
from __future__ import annotations

import os
import shutil
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

NAME = "Scan Moire Removal"


def documents() -> Path:
    if os.name == "nt":                     # the folder may have been moved to another drive
        import ctypes
        path = ctypes.create_unicode_buffer(260)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, path) == 0 and path.value:
            return Path(path.value)
    return Path.home() / "Documents"


def data() -> Path:
    """The variable is for the tests, which must not touch the real folder."""
    given = os.environ.get("SCAN_MOIRE_REMOVAL_DATA")
    return Path(given) if given else documents() / "Karpuzikov Tools" / NAME


def logs() -> Path:
    return data() / "logs"


def latest_log() -> Path | None:
    try:
        return max(logs().glob("*.log"), key=lambda path: path.stat().st_mtime_ns, default=None)
    except OSError:
        return None


def new_session() -> Path:
    """A folder for results that are not saved yet. What a crash left behind goes after a week."""
    home = data() / "sessions"
    for old in home.glob("*") if home.exists() else ():
        if time.time() - old.stat().st_mtime > 7 * 86400:
            shutil.rmtree(old, ignore_errors=True)
    path = home / f"{datetime.now():%Y-%m-%d-%H-%M-%S}-{uuid.uuid4().hex[:6]}"
    path.mkdir(parents=True)
    return path


class Log:
    """A new file for one run. Work goes on when it cannot be written; `problem` then says why."""

    def __init__(self, kind: str):
        self.path, self.problem, self._file = None, "", None
        try:
            logs().mkdir(parents=True, exist_ok=True)
            path = logs() / f"{kind}-{datetime.now():%Y-%m-%d-%H-%M-%S}-{uuid.uuid4().hex[:6]}.log"
            self._file, self.path = open(path, "x", encoding="utf-8"), path
        except OSError as error:
            self.problem = error.strerror or type(error).__name__
        from . import __version__
        self.write(f"Scan Moiré Removal {__version__}, Python {sys.version.split()[0]}, {sys.platform}")

    def write(self, text: str):
        if self._file is None:
            return
        try:
            self._file.write(f"{datetime.now():%H:%M:%S.%f}"[:-3] + f"  {text}\n")
            self._file.flush()
        except OSError as error:
            self.problem = error.strerror or type(error).__name__
            self.close()

    def close(self):
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None


def reason(error: BaseException) -> str:
    """What went wrong, without the full path that system errors carry."""
    if isinstance(error, OSError) and error.strerror:
        return error.strerror
    if type(error).__name__ == "UnidentifiedImageError":
        return "not a readable picture"
    return str(error) or type(error).__name__


def reveal(path: Path):
    """Shows a file in its folder, or opens a folder. If it is gone, the nearest folder that is there."""
    import subprocess
    path = Path(path)
    while not path.exists() and path != path.parent:
        path = path.parent
    if os.name == "nt":
        subprocess.Popen(f'explorer "{path}"' if path.is_dir() else f'explorer /select,"{path}"')
    else:
        subprocess.Popen(["xdg-open", str(path if path.is_dir() else path.parent)])


def open_file(path: Path):
    if os.name == "nt":
        os.startfile(path)
    else:
        import subprocess
        subprocess.Popen(["xdg-open", str(path)])
