"""Puts the program into one file: python build.py [OUTPUT.pyw]"""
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


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "Scan Moire Removal.pyw")
    target.write_text(build(), encoding="utf-8", newline="\n")
    print(target)
