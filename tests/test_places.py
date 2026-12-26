"""Data on other drives, late files, damaged files and saved choices."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from test_dashboard import (
    AppTest,
    choose,
    fail_on_error,
    go,
    metric,
    open_files,
    press,
    saved_folder,
    widget,
)

from bl2proton import io, places
from bl2proton.io import LostFile, open_waveforms, read_block, scan_folder
from bl2proton.process import read_measurement
from bl2proton.settings import SPEC, Settings

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
FILES = ROOT / "example_data" / "files"


@pytest.fixture()
def home(tmp_path):
    """A home folder with two Google accounts, as on a Mac."""
    cloud = tmp_path / "Library" / "CloudStorage"
    for account in ("lab@example.org", "me@example.org"):
        (cloud / f"GoogleDrive-{account}" / "My Drive").mkdir(parents=True)
    (cloud / "OneDrive-Personal").mkdir()
    shutil.copytree(FILES / "9107", cloud / "GoogleDrive-me@example.org" / "My Drive" / "9107")
    return tmp_path


def test_google_drive_is_found(home):
    found = places.google_drives(home, "darwin")
    assert [places.name_of(p) for p in found] == ["lab@example.org", "me@example.org"]
    assert places.is_cloud(found[1] / "My Drive" / "9107")
    assert not places.is_cloud("/Users/me/data") and places.is_cloud("G:\\My Drive\\data")
    assert places.google_drives(home, "linux") == []


def test_external_drives(tmp_path):
    (tmp_path / "BL2 disk").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "Macintosh HD").symlink_to("/")
    assert [p.name for p in places.external_drives("darwin", tmp_path)] == ["BL2 disk"]


def test_hidden_copies_and_links(tmp_path):
    """macOS puts ._ files on USB disks, and shortcuts of Google Drive are links."""
    real = tmp_path / "real"
    shutil.copytree(FILES / "9107", real)
    name = next(real.glob("*_1.dat")).name
    (real / f"._{name}").write_bytes(b"x" * 100)
    (real / "loop").symlink_to(real)
    root = tmp_path / "root"
    root.mkdir()
    (root / "shortcut").symlink_to(real)
    files = scan_folder(root)
    assert len(files) == len(list(FILES.glob("9107/*.dat")))
    assert (files["problem"] == "").all()


class Late:
    """Files that need a few attempts, like the ones on a slow connection."""

    def __init__(self, monkeypatch, fails):
        self.left, self.slept = dict(fails), []
        monkeypatch.setattr(io.time, "sleep", self.slept.append)
        monkeypatch.setattr(io, "open", self.open, raising=False)

    def open(self, path, mode):
        if self.left.get(path.name, 0) > 0:
            self.left[path.name] -= 1
            raise OSError("not here yet")
        return open(path, mode)


def test_late_files_are_waited_for(home, monkeypatch):
    folder = places.google_drives(home, "darwin")[1] / "My Drive" / "9107"
    files = scan_folder(folder)
    names = list(files["file"])
    late = Late(monkeypatch, {names[0]: 3, names[1]: 2})
    got = read_measurement(files, Settings(), (SPEC,))
    assert sum(late.slept) == 1 + 2 + 3 + 1 + 2
    want = read_measurement(scan_folder(FILES / "9107"), Settings(), (SPEC,))
    pd.testing.assert_frame_equal(got[0], want[0])
    pd.testing.assert_frame_equal(got[2], want[2])


def test_lost_file_stops_with_its_name(home, monkeypatch):
    path = next((places.google_drives(home, "darwin")[1] / "My Drive" / "9107").glob("*_1.dat"))
    late = Late(monkeypatch, {path.name: 999})
    with pytest.raises(LostFile, match=f"{path.name}.*Google Drive"):
        open_waveforms(path)
    assert sum(late.slept) == sum(io.WAITS)
    late.slept.clear()
    with pytest.raises(LostFile):
        open_waveforms(path, [0], patient=False)
    assert sum(late.slept) == 3


def test_local_file_is_not_waited_for(tmp_path, monkeypatch):
    place = tmp_path / "short.dat"
    place.write_bytes(b"1234")
    late = Late(monkeypatch, {})
    with pytest.raises(LostFile, match="disk is connected"):
        read_block(place, 0, 10)
    assert not late.slept


def test_single_records_equal_the_whole_file():
    path = next(FILES.glob("9107/*_1.dat"))
    whole = open_waveforms(path)
    for rows in ([5], [3, 0, 7], list(range(0, len(whole), 2))):
        assert np.array_equal(open_waveforms(path, rows), whole[rows])
    with pytest.raises(ValueError, match="fewer records"):
        open_waveforms(path, [len(whole)])


@pytest.fixture()
def damaged(tmp_path):
    """Series 9107 with a running count that goes down in one of its two runs."""
    folder = tmp_path / "files"
    shutil.copytree(FILES / "9107", folder)
    path = sorted(folder.glob("*_6.dat"))[0]
    data = np.fromfile(path, "<i4").reshape(22, -1)
    data[2, 500] = 0
    data.tofile(path)
    return folder


def test_damaged_run_is_reported(damaged):
    files = scan_folder(damaged)
    with pytest.raises(ValueError, match="goes down"):
        read_measurement(files, Settings(), (SPEC,))
    left_out = []
    events, runs, monitor = read_measurement(files, Settings(), (SPEC,), left_out=left_out)
    assert len(left_out) == 1 and "goes down" in left_out[0]["reason"]
    assert len(runs) == 1 == monitor["run"].nunique()
    assert left_out[0]["run"] not in set(events["run"])


def test_more_records_than_openings(tmp_path):
    shutil.copytree(FILES / "9107", tmp_path / "f")
    path = sorted((tmp_path / "f").glob("*_6.dat"))[0]
    np.fromfile(path, "<i4").reshape(22, -1)[:, :100].tofile(path)
    left_out = []
    read_measurement(scan_folder(tmp_path / "f"), Settings(), (SPEC,), left_out=left_out)
    assert "only 100 openings" in left_out[0]["reason"]


def test_damaged_run_on_the_page(damaged, tmp_path):
    at = open_files(damaged, save=tmp_path / "saved")
    assert "damaged" in at.success[0].value
    assert len(at.session_state["data"].left_out) == 1
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    choose(at, "text_input", "Folder of the saved", str(saved_folder(tmp_path / "saved")))
    fail_on_error(next(b for b in at.button if b.label == "Open").click().run())
    assert len(at.session_state["data"].left_out) == 1


def test_folder_list_reaches_the_drive(home, monkeypatch):
    drives = places.google_drives(home, "darwin")
    monkeypatch.setattr(places, "google_drives", lambda *a: drives)
    monkeypatch.setattr(places, "external_drives", lambda *a: [])
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    choose(at, "radio", "Files", "external")
    assert any("No external drive" in i.value for i in at.info)
    choose(at, "radio", "Files", "google")
    choose(at, "radio", "Account", str(drives[1]))
    choose(at, "selectbox", "Open a folder inside", "My Drive")
    choose(at, "selectbox", "Open a folder inside", "9107")
    press(at, "Use this folder")
    assert widget(at, "text_input", "Folder with").value == str(drives[1] / "My Drive" / "9107")
    assert metric(at, "Proton files") == "2"
    choose(at, "toggle", "Save the analysis", False)
    press(at, "Read the files")
    assert len(at.session_state["data"].runs) == 2


def test_no_google_drive(monkeypatch):
    monkeypatch.setattr(places, "google_drives", lambda *a: [])
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(at.run())
    go(at, "files")
    choose(at, "radio", "Files", "google")
    assert any("Google Drive for" in i.value for i in at.info)


def test_choices_come_back(tmp_path):
    """Everything that was chosen is there again after opening a saved analysis."""
    at = open_files(FILES)
    choose(at, "radio", "Energy and time from", "trap")
    choose(at, "radio", "Count protons", "direct")
    go(at, "calibration")
    choose(at, "number_input", "Gain", 51.0)
    go(at, "protons")
    choose(at, "number_input", "Signal from", 20.0)
    choose(at, "radio", "Apply the cut to", "both")
    choose(at, "number_input", "Low (keV)", 12.0)
    choose(at, "radio", "Place the band", "all")
    go(at, "monitor")
    choose(at, "number_input", "Background length", 1.2)
    go(at, "lifetime")
    choose(at, "number_input", "Areal density", 39.5)
    go(at, "series")
    choose(at, "toggle", "Correct for the trap", True)
    at.session_state["runs_off"] = {(9107, int(at.session_state["data"].runs["run"].iloc[-1]))}
    go(at, "lifetime")
    life = metric(at, "Neutron lifetime")
    go(at, "export")
    choose(at, "text_input", "Folder", str(tmp_path))
    choose(at, "multiselect", "Tables with every event", [])
    press(at, "Save the analysis")
    saved = json.loads((saved_folder(tmp_path) / "choices.json").read_text())
    assert saved["runs_off"] and saved["method"] == "trap"
    new = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    fail_on_error(new.run())
    go(new, "files")
    choose(new, "text_input", "Folder of the saved", str(saved_folder(tmp_path)))
    fail_on_error(next(b for b in new.button if b.label == "Open").click().run())
    go(new, "lifetime")
    assert metric(new, "Neutron lifetime") == life
    go(new, "protons")
    assert widget(new, "number_input", "Signal from").value == pytest.approx(20.0)
    assert widget(new, "number_input", "Low (keV)").value == pytest.approx(12.0, rel=1e-3)
