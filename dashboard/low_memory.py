"""Keep the online version small. Its server has little memory for each app."""

import ctypes
import sys
import threading

import plotly.io as pio
from state import online

from bl2proton import editor

_one_picture = threading.Lock()
_drawn = 0


def picture(fig, kind: str, dpi: int = 600, size: dict | None = None) -> bytes:
    """The figure as PNG, SVG or PDF. Visitors of the online version take turns."""
    global _drawn
    with _one_picture:
        made = editor.image(fig, kind, dpi, size)
        _drawn += 1
        if online() and _drawn % 4 == 0:  # it grows with every picture
            pio.kaleido.scope._shutdown_kaleido()
    return made


def give_memory_back() -> None:
    """Return the memory that a page no longer needs.

    The program that draws the pictures would keep a few hundred MB, and Python
    does not return free memory by itself.
    """
    if not online():
        return
    if _one_picture.acquire(blocking=False):
        try:
            pio.kaleido.scope._shutdown_kaleido()
        finally:
            _one_picture.release()
    if sys.platform == "linux":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except (OSError, AttributeError):
            pass
