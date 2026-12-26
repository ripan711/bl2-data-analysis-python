"""The program makes the same synthetic data as one run of the generator."""

import functools
import hashlib
import http.server
import threading
import zipfile

import pandas as pd
import pytest

from bl2proton.example import (
    ELECTRODES,
    FIRST_SERIES,
    download_example,
    make_example,
)
from bl2proton.io import scan_folder
from bl2proton.process import load_analysis, read_measurement
from bl2proton.settings import Settings
from bl2proton.synthetic import write_measurement


def test_same_data_in_small_steps(tmp_path):
    seen = []
    target = tmp_path / "example_data"
    make_example(target, runs=3, kept=1, openings=1000, progress=lambda i, n, t: seen.append(i / n))
    assert seen == sorted(seen) and seen[-1] == 1
    assert [p.name for p in tmp_path.iterdir()] == ["example_data"]

    write_measurement(tmp_path / "all", runs=3, openings=1000)
    events, runs, monitor = read_measurement(scan_folder(tmp_path / "all"), Settings())
    tables, _ = load_analysis(target / "analysis")
    keys = ["series", "run", "record"] if "record" in events else ["series", "run"]
    for new, old in ((tables["events"], events), (tables["monitor"], monitor)):
        by = [k for k in keys if k in old]
        shared = [c for c in old if c in new]
        pd.testing.assert_frame_equal(
            new.sort_values(by, kind="stable")[shared].reset_index(drop=True),
            old.sort_values(by, kind="stable")[shared].reset_index(drop=True), check_dtype=False)
    assert len(tables["runs"]) == len(runs) == 3 * len(ELECTRODES)
    kept = scan_folder(target / "files")
    assert sorted(kept["series"].unique()) == [FIRST_SERIES + i for i in range(len(ELECTRODES))]
    assert len(kept) == 2 * len(ELECTRODES)
    for name in ("series.csv", "am241_example.csv", "generator.json"):
        assert (target / "files" / name).read_bytes() == (tmp_path / "all" / name).read_bytes()


@pytest.fixture
def server(tmp_path):
    """A small web server with a packed example in it."""
    web = tmp_path / "web"
    web.mkdir()
    with zipfile.ZipFile(web / "example_data.zip", "w") as archive:
        archive.writestr("example_data/analysis/settings.yaml", "new")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(web))
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler) as made:
        threading.Thread(target=made.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{made.server_port}/example_data.zip", web / "example_data.zip"
        made.shutdown()


def test_download(server, tmp_path):
    address, file = server
    target, seen = tmp_path / "example_data", []
    right = hashlib.sha256(file.read_bytes()).hexdigest()
    download_example(target, lambda share, text: seen.append(share), address, right)
    assert (target / "analysis" / "settings.yaml").read_text() == "new" and seen[-1] == 1


def test_wrong_download_changes_nothing(server, tmp_path):
    address, _ = server
    target = tmp_path / "example_data"
    target.mkdir()
    (target / "old.txt").write_text("old")
    with pytest.raises(ValueError, match="not complete"):
        download_example(target, None, address, "0" * 64)
    with pytest.raises(OSError):
        download_example(target, None, address + "x", "0" * 64)
    assert (target / "old.txt").read_text() == "old"
    assert not (tmp_path / "example_data_in_work").exists()
