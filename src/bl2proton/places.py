"""Find the places where the data can be: this computer, an external drive, Google Drive.

The program does not sign in to Google. It uses Google's own program Drive for
desktop, which shows the Drive as a folder or a disk. With its setting "Stream
files" the data stay on the internet, and a file comes to this computer only
when it is read.
"""

from __future__ import annotations

import os
import re
import string
import sys
from pathlib import Path

COMPUTER, EXTERNAL, GOOGLE = "computer", "external", "google"
_CLOUD = re.compile(
    r"[/\\](CloudStorage|My Drive|Shared drives|Google Drive|GoogleDrive[^/\\]*)([/\\]|$)", re.I)


def is_cloud(path: str | Path) -> bool:
    """True when a file may first have to come from the internet."""
    return bool(_CLOUD.search(str(path)))


def folders(place: Path) -> list[Path]:
    """Folders that can be opened, without the hidden ones."""
    try:
        return sorted((p for p in place.iterdir() if not p.name.startswith((".", "$"))
                       and p.is_dir()), key=lambda p: p.name.lower())
    except OSError:
        return []


def _letters() -> list[Path]:
    return [p for p in (Path(f"{c}:\\") for c in string.ascii_uppercase[3:]) if p.exists()]


def google_drives(home: Path | None = None, system: str = sys.platform) -> list[Path]:
    """Every Google Drive of this computer. There is one for each account."""
    home = home or Path.home()
    found = []
    if system == "win32":
        found += [p for p in _letters() if (p / "My Drive").is_dir()]
    if system == "darwin":
        found += [p for p in folders(home / "Library" / "CloudStorage")
                  if p.name.startswith("GoogleDrive")]
        found += [p for p in (Path("/Volumes/GoogleDrive"),) if p.is_dir()]
    # With the setting "Mirror files" it is an ordinary folder.
    found += [p for p in (home / "My Drive", home / "Google Drive") if p.is_dir()]
    return found


def external_drives(system: str = sys.platform, volumes: Path | None = None) -> list[Path]:
    """USB disks and other drives that are connected now."""
    if system == "win32":
        return [p for p in _letters() if not (p / "My Drive").is_dir()]
    if system == "darwin":
        places = folders(volumes or Path("/Volumes"))
        return [p for p in places
                if p.resolve() != Path("/") and not p.name.startswith(("com.apple", "GoogleDrive"))]
    user = os.environ.get("USER", "")
    roots = [volumes] if volumes else [Path("/media") / user, Path("/run/media") / user]
    return [p for root in roots for p in folders(root)]


def roots(place: str) -> list[Path]:
    """Folders where the search in a place begins."""
    if place == GOOGLE:
        return google_drives()
    return external_drives() if place == EXTERNAL else [Path.home()]


def name_of(root: Path) -> str:
    """Short name of a drive. For Google Drive it is the account."""
    return root.name.replace("GoogleDrive-", "") or str(root)
