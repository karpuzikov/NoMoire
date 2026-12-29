"""Scan Moiré Removal, the whole program in one file. Double-click it to start.

It keeps its Python packages, logs and settings in Documents/Karpuzikov Tools/Scan Moire Removal
and installs the packages on the first start.
The parts of the program follow below as text; they are put together by build.py.
"""
import importlib.util
import os
import subprocess
import sys
from importlib.abc import InspectLoader, MetaPathFinder
from pathlib import Path

HERE = Path(__file__).resolve()
WINDOWS = os.name == "nt"
REQUIREMENTS = {REQUIREMENTS}
PARTS = {}

{PARTS}

class Parts(MetaPathFinder, InspectLoader):
    """Lets Python import the parts from this file."""

    def find_spec(self, name, path=None, target=None):
        if name in PARTS:
            return importlib.util.spec_from_loader(name, self, origin=str(HERE), is_package=name == "descreen")

    def is_package(self, name):
        return name == "descreen"

    def get_source(self, name):
        return PARTS[name]


sys.meta_path.insert(0, Parts())
from descreen import places  # noqa: E402

HOME = places.data() / "dependencies"


def python(windowed=False) -> Path:
    if WINDOWS:
        return HOME / "Scripts" / ("pythonw.exe" if windowed else "python.exe")
    return HOME / "bin" / "python"


def read(name) -> str:
    try:
        return (HOME / name).read_text()
    except OSError:
        return ""


def ready() -> bool:
    return python().exists() and read("installed.txt").split() == REQUIREMENTS and bool(read("torch.txt"))


def tell(message):
    if WINDOWS:
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, message, "Scan Moiré Removal", 0x30)
    else:
        print(message, file=sys.stderr)


def install() -> bool:
    """Runs in a window of its own that shows the progress. False if the program cannot start."""
    log = places.Log("startup")
    pip = [str(python()), "-m", "pip", "install", *(["--log", str(log.path)] if log.path else [])]
    try:
        if read("installed.txt").split() != REQUIREMENTS or not python().exists():
            print("Installing what the program needs. This takes a few minutes.", flush=True)
            if not python().exists():
                HOME.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([sys.executable, "-m", "venv", str(HOME)], check=True)
            subprocess.run([*pip, *REQUIREMENTS], check=True)
            (HOME / "installed.txt").write_text("\n".join(REQUIREMENTS) + "\n")
    except (OSError, subprocess.CalledProcessError) as error:
        log.write(f"Installation failed: {error}")
        print(f"\nInstallation failed: {places.reason(error)}\nCheck the internet connection and start the program again.")
        return False
    if not read("torch.txt"):
        from shutil import which
        kind = "cu132" if which("nvidia-smi") else "cpu"
        print("Installing PyTorch for the Reverse print mode. This is a large download, only once.", flush=True)
        if subprocess.run([*pip, "torch", "--index-url", f"https://download.pytorch.org/whl/{kind}"]).returncode:
            print("\nPyTorch could not be installed. The Filter mode works without it; Reverse print will not.")
            input("Press Enter to start the program. ")
        else:
            (HOME / "torch.txt").write_text(kind + "\n")
    return True


def start(arguments) -> int:
    """The program itself, inside its own Python."""
    if arguments[:1] == ["--window"] or not arguments:
        try:
            from descreen.app import run
            return run(arguments[1:])
        except Exception as error:      # there is no console that could show it
            import traceback
            places.Log("startup").write(traceback.format_exc())
            tell(f"The program could not start: {places.reason(error)}")
            return 1
    from descreen.cli import main
    return main(arguments)


def open_window(arguments):
    subprocess.Popen([str(python(windowed=True)), str(HERE), "--window", *arguments])


def launch(arguments) -> int:
    """Hand over to the program's own Python, after installing it if needed."""
    if sys.version_info < (3, 11):
        tell("Python 3.11 or newer is needed. Get it from https://www.python.org/downloads/")
        return 1
    if arguments[:1] == ["--install"]:
        arguments = arguments[1:]
        if not install():
            input("Press Enter to close. ")
            return 1
        open_window(arguments)
        return 0
    if sys.stdout is not None and arguments:         # a command line waits for the result
        if not ready() and not install():
            return 1
        return subprocess.call([str(python()), str(HERE), *arguments])
    if ready():
        open_window(arguments)          # with the scans and folders that were dropped on this file, if any
        return 0
    console = Path(sys.executable).with_name("python.exe") if WINDOWS else sys.executable
    subprocess.Popen([str(console), str(HERE), "--install", *arguments],
                     creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    return 0


if __name__ == "__main__":
    inside = HOME.exists() and Path(sys.prefix).resolve() == HOME.resolve()
    sys.exit((start if inside else launch)(sys.argv[1:]))
