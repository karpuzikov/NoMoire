#!/usr/bin/env python3
"""Fail when new content carries personal data.

    privacy_check.py staged            what is about to be committed
    privacy_check.py message FILE      a commit message
    privacy_check.py range A..B ...    new commits: identities, messages, added lines

Holds patterns only. This PC's user and computer names are read at run time.
"""
import os
import re
import subprocess
import sys

PLACEHOLDER = r"(?:user|username|name|you|yourname|public|default|runner|runneradmin|<[^>]*>|%\w+%|\$\w+|\.\.\.|\*)"
END = r"(?![\w.-])"

RULES = {
    "email address": re.compile(
        r"(?<![\w.+-])(?!(?:noreply|git)@)[\w.+-]+@(?!(?:users\.noreply\.github\.com|noreply\.|example\.))[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w-])"
    ),
    "user profile path": re.compile(
        r"(?i)(?:[A-Z]:|/[a-z])(?:\\+|/)Users(?:\\+|/)(?!" + PLACEHOLDER + END + r")[^\\/\s\"'<>|]+"
        r"|(?<![\w.])/(?:home|Users)/(?!" + PLACEHOLDER + END + r")[\w.-]+/(?:Desktop|Documents|Downloads|Pictures|Music|\.config)\b"
    ),
    "path on a data drive": re.compile(
        r"(?<![A-Za-z0-9])[D-Z]:(?:\\{1,2}|/)(?!(?:path|to|a|x|example)(?![\w]))(?=[\w!@$ ]{2})[^\"'<>|\r\n]{2,40}"
    ),
    "computer name": re.compile(r"\b(?:DESKTOP|LAPTOP)-[A-Z0-9]{7}\b"),
    "private network address": re.compile(r"(?<![\d.])(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])"),
    "phone number": re.compile(r"(?<![\w+.])\+\d{1,3}[ -]\(?\d{2,3}\)?[ -]\d{3}[ -]?\d{2}[ -]?\d{2}(?!\d)"),
    "token or key": re.compile(
        r"gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{40,}|sk-(?:ant-)?[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16}"
        r"|xox[baprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    ),
    "password or cookie": re.compile(
        r"(?i)\b(?:password|passwd|client_secret|session_?cookie)\b\s*[:=]\s*[\"'][^\"'\s<>{}$%]{6,}[\"']"
    ),
}


def local_rules():
    """Values of this PC, never written to the repository."""
    rules = {}
    pc = os.environ.get("COMPUTERNAME", "")
    if len(pc) > 3 and not os.environ.get("CI"):
        rules["this computer's name"] = re.compile(r"(?i)(?<![\w-])" + re.escape(pc) + r"(?![\w-])")
    return rules


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout.decode("utf-8", "replace")


def scan(text, where, found):
    for kind, rx in {**RULES, **local_rules()}.items():
        if rx.search(text):
            found.append(f"{where}: {kind}")  # the value itself is never printed


def scan_diff(diff, label, found):
    path, line = "?", 0
    for row in diff.split("\n"):
        if row.startswith("+++ "):
            path = row[6:] if row.startswith("+++ b/") else row[4:]
            scan(path, f"{label}file name {path}", found)
        elif row.startswith("@@"):
            line = int(re.search(r"\+(\d+)", row).group(1))
        elif row.startswith("+"):
            scan(row[1:], f"{label}{path}:{line}", found)
            line += 1


def check_email(email, who, found):
    if not (email.endswith("@users.noreply.github.com") or email.startswith("noreply@") or "[bot]" in email):
        found.append(f"{who}: email is not a GitHub noreply address")


def main(argv):
    found = []
    mode = argv[0] if argv else "staged"
    if mode == "staged":
        for var in ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT"):
            check_email(re.search(r"<(.*?)>", git("var", var)).group(1), var.split("_")[1].lower(), found)
        scan_diff(git("diff", "--cached", "-U0", "--no-color"), "", found)
    elif mode == "message":
        with open(argv[1], encoding="utf-8", errors="replace") as f:
            scan("".join(l for l in f if not l.startswith("#")), "commit message", found)
    else:
        for commit in git("rev-list", *argv[1:]).split():
            short = commit[:10]
            author, committer, body = git("show", "-s", "--format=%ae%x00%ce%x00%B", commit).split("\0", 2)
            check_email(author, f"{short} author", found)
            check_email(committer, f"{short} committer", found)
            scan(body, f"{short} message", found)
            scan_diff(git("show", "--format=", "-U0", "--no-color", commit), f"{short} ", found)
    if found:
        print("Personal data check failed:", *dict.fromkeys(found), sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
