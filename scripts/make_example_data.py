"""Make the synthetic data of the program in the folder example_data.

The button "Make the synthetic data" of the dashboard starts this program too.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bl2proton.example import RUNS, make_example  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", default=ROOT / "example_data", type=Path)
    parser.add_argument("--runs", type=int, default=RUNS, help="runs for each trap length")
    choice = parser.parse_args()
    make_example(choice.folder, choice.runs,
                 progress=lambda i, n, text: print(f"{i}/{n} {text}", flush=True))
    print(f"The synthetic data are in {choice.folder}")
