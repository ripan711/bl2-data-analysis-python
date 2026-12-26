"""Install what the program needs on the first start, then open the dashboard."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
LOCK = ROOT / "requirements.lock.txt"
STAMP = VENV / "installed.sha256"


def run(*command: str) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def install(force: bool) -> None:
    wanted = hashlib.sha256(LOCK.read_bytes()).hexdigest()
    done = STAMP.read_text(encoding="utf-8") if STAMP.exists() else ""
    if PYTHON.exists() and done == wanted and not force:
        return
    print("Installing the packages. This takes a few minutes the first time.")
    venv.EnvBuilder(with_pip=True, clear=True).create(VENV)
    run(str(PYTHON), "-m", "pip", "install", "--upgrade", "pip")
    run(str(PYTHON), "-m", "pip", "install", "-r", str(LOCK))
    run(str(PYTHON), "-m", "pip", "install", "--no-deps", "-e", str(ROOT))
    STAMP.write_text(wanted, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reinstall", action="store_true", help="install everything again")
    parser.add_argument("--check", action="store_true", help="install and test, without opening")
    choice = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] <= (3, 13):
        print("Please use Python 3.11, 3.12 or 3.13. "
              f"This is Python {sys.version_info[0]}.{sys.version_info[1]}.")
        return 2
    try:
        install(choice.reinstall)
        if choice.check:
            run(str(PYTHON), "-c",
                "import bl2proton, kaleido, plotly, pyarrow, scipy, streamlit;"
                "print('Installation is fine. Version', bl2proton.__version__)")
        else:
            run(str(PYTHON), "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py"),
                "--server.maxUploadSize", "2000")
    except KeyboardInterrupt:
        return 0
    except subprocess.CalledProcessError as error:
        print(f"\nA command failed with code {error.returncode}. "
              "Try again with: python start_bl2.py --reinstall")
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
