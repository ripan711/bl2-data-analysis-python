import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def pytest_sessionstart(session):
    """The tests use the synthetic data. Make them if they are not here yet."""
    if not (ROOT / "example_data" / "analysis" / "settings.yaml").exists():
        print("Making the synthetic data for the tests. This takes a few minutes.")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_example_data.py")],
                       check=True, stdout=subprocess.DEVNULL)


@pytest.fixture(scope="session")
def igor_folder(tmp_path_factory):
    """Example files that come with my Igor Pro version of this analysis."""
    folder = tmp_path_factory.mktemp("igor")
    with zipfile.ZipFile(ROOT / "tests" / "igor_examples.zip") as archive:
        archive.extractall(folder)
    return folder
