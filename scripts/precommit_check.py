"""Refuse a commit that would put secrets or private data into git.

Checks every staged file:
  - path is not a secrets file or under a private/raw data folder;
  - content contains none of the actual values from APIS.txt / .env;
  - content has no Telegram-token-shaped strings.
Installed as .git/hooks/pre-commit by:  python scripts/precommit_check.py --install
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

FORBIDDEN_PATHS = re.compile(r"(^|/)(\.env|APIS\.txt)$|^data/(private|raw|processed|state)/|^\.certs/|\.pem$")
TOKEN = re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b")


def staged_files() -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if p]


def secret_values() -> list[str]:
    from crisislab import keys

    keys.load.cache_clear()
    return [v for v in keys.load(ROOT).values() if len(v) >= 6]


def main() -> int:
    problems = []
    secrets = secret_values()
    for path in staged_files():
        if FORBIDDEN_PATHS.search(path):
            problems.append(f"{path}: private/secret path")
            continue
        blob = subprocess.run(["git", "show", f":{path}"], cwd=ROOT, capture_output=True).stdout
        text = blob.decode("utf-8", errors="ignore")
        if TOKEN.search(text):
            problems.append(f"{path}: looks like a Telegram bot token")
        if any(s in text for s in secrets):
            problems.append(f"{path}: contains a value from APIS.txt/.env")
    if problems:
        print("COMMIT BLOCKED:\n  " + "\n  ".join(problems))
        return 1
    print("precommit_check: ok")
    return 0


def install() -> None:
    hook = ROOT / ".git" / "hooks" / "pre-commit"
    hook.write_text(
        "#!/bin/sh\n"
        "PY=.venv/Scripts/python.exe\n"
        '[ -x "$PY" ] || PY=.venv/bin/python\n'
        '[ -x "$PY" ] || PY=python\n'
        'exec "$PY" scripts/precommit_check.py\n', encoding="utf-8")
    print(f"installed {hook}")


if __name__ == "__main__":
    if "--install" in sys.argv:
        install()
    else:
        sys.exit(main())
