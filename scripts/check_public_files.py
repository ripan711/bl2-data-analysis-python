"""Stop if anything other than the artificial example data would be published."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example_data"
SKIP = {".venv", ".git", "build", "dist"}

# The program makes the synthetic data itself, so git leaves this folder out.
found = []
for path in ROOT.rglob("*"):
    if SKIP & set(path.relative_to(ROOT).parts) or not path.is_file():
        continue
    if path.suffix.lower() in {".dat", ".parquet"}:
        example = EXAMPLE in path.parents
        if not example or (path.suffix.lower() == ".dat" and not path.name.startswith("s_91")):
            found.append(path.relative_to(ROOT))
if found:
    print("These data files should not be in the public repository:")
    print("\n".join(f"  {path}" for path in found))
    sys.exit(1)
print("Only the artificial example data are here.")
