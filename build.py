"""Puts the program into one file: python build.py [OUTPUT.pyw]"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent


def build() -> str:
    parts = []
    for path in sorted((HERE / "descreen").glob("*.py")):
        if path.stem == "__main__":
            continue
        text = path.read_text(encoding="utf-8")
        assert "'''" not in text and not text.endswith("\\"), path
        name = "descreen" if path.stem == "__init__" else f"descreen.{path.stem}"
        parts.append(f"# {'-' * 60} {name}\nPARTS[{name!r}] = r'''{text}'''\n\n")
    needs = (HERE / "requirements.txt").read_text().split()
    return ((HERE / "start.py").read_text(encoding="utf-8")
            .replace("{REQUIREMENTS}", repr(needs)).replace("{PARTS}\n", "\n".join(parts)))


def file_name() -> str:
    """The version is part of the name, with two digits so that files sort in order."""
    version = re.search(r'__version__ = "(.+)"', (HERE / "descreen" / "__init__.py").read_text(encoding="utf-8"))[1]
    major, minor, patch = map(int, version.split("."))
    return f"Scan Moire Removal v{major}.{minor:02}.{patch:02}.pyw"


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / file_name())
    target.write_text(build(), encoding="utf-8", newline="\n")
    print(target)
