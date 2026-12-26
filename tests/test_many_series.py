"""Series that are read one after the other, their own tables and the summary."""

import json
import shutil
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))

import state as s  # noqa: E402

from bl2proton.figures import proton_trap  # noqa: E402
from bl2proton.io import scan_folder  # noqa: E402
from bl2proton.settings import METHODS, SPEC  # noqa: E402
from bl2proton.trap import TRAPS  # noqa: E402


@pytest.fixture
def folders(tmp_path):
    """The files of three series in three folders, as after three measurements."""
    out = {}
    for number in (9101, 9104, 9107):
        place = tmp_path / f"S_{number}"
        shutil.copytree(s.EXAMPLE / "files" / str(number), place)
        pd.DataFrame({"series": [number], "electrodes": [number - 9098], "trap_ms": [20.0]}).to_csv(
            place / "series.csv", index=False)
        out[number] = place
    st.session_state.clear()
    yield out
    st.session_state.clear()


def read(place, keep=True, methods=("spec",)):
    s.load_files(scan_folder(place), place, methods, keep=keep)


def test_series_add_up_and_keep_their_own_tables(folders, tmp_path):
    for n, (number, place) in enumerate(folders.items(), start=1):
        read(place)
        assert len(s.summary()) == n
        assert s.active_series() == number
    where = s.save_everything(tmp_path / "saved", ["csv"])
    for number in folders:
        for kind in ("runs", "events", "neutrons"):
            table = pd.read_csv(f"{where}/{kind}_{number}.csv")
            assert set(table["series"]) == {number}
    runs = pd.read_csv(f"{where}/runs_9104.csv")
    assert list(runs)[:4] == ["series", "proton_file", "proton_file_mb", "events"]
    first = folders[9104] / runs["proton_file"][0]
    assert runs["proton_file_mb"][0] == pytest.approx(first.stat().st_size / 1e6)
    summary = pd.read_csv(f"{where}/summary.csv").set_index("series")
    assert summary["grounded_electrodes"].tolist() == [3, 6, 9]
    assert summary["total_trap_time_s"].tolist() == pytest.approx([2 * 200.94] * 3)
    for number, row in summary.iterrows():
        total = s.count("spec", number).total
        assert (row["signal_counts"], row["protons_poisson"]) == pytest.approx(
            (total["signal"], total["poisson"]))
    life, used, _ = s.fit(s.results("spec"), "poisson")
    assert len(used) == 3 and np.isfinite(life.seconds)


def test_same_numbers_in_one_reading_or_three(folders, tmp_path):
    for place in folders.values():
        read(place)
    one = s.summary()
    whole = tmp_path / "all"
    for place in folders.values():
        shutil.copytree(place, whole / place.name)
    st.session_state.clear()
    read(whole)
    two = s.summary()
    same = ["series", "events", "signal_counts", "protons_poisson", "protons_direct",
            "alphas_tritons"]
    pd.testing.assert_frame_equal(one[same], two[same])


def test_series_left_out_of_the_fit_keeps_its_row(folders):
    for place in folders.values():
        read(place)
    before = s.summary()
    table = s.series_info().copy()
    table.loc[table["series"] == 9104, "use"] = False
    s.set_series_info(table)
    after = s.summary()
    assert after["use"].tolist() == [True, False, True]
    pd.testing.assert_frame_equal(before.drop(columns="use"), after.drop(columns="use"))
    assert [r.series for r in s.results("spec")] == [9101, 9107]


def test_what_cannot_be_mixed(folders):
    read(folders[9101])
    with pytest.raises(ValueError, match="same methods"):
        read(folders[9104], methods=METHODS)
    now = s.settings()
    s.set_settings(replace(now, spec=replace(now.spec, search_stop=now.spec.search_stop - 100)))
    assert s.to_extract() == (SPEC,)
    with pytest.raises(ValueError, match="waveform settings"):
        read(folders[9104])
    assert s.summary()["series"].tolist() == [9101]
    read(folders[9104], keep=False)
    assert s.summary()["series"].tolist() == [9104]


def test_series_read_again_replaces_itself(folders):
    read(folders[9101])
    read(folders[9104])
    s.set_series_info(s.series_info().assign(note=["first", "second"]))
    st.session_state["runs_off"] = {(9101, 8), (9104, 8)}
    read(folders[9101])
    assert sorted(s.summary()["series"]) == [9101, 9104]
    assert s.runs_off() == {(9104, 8)}
    assert not s.data().runs.duplicated(["series", "run"]).any()


def test_example_never_mixes_with_measured_files(folders):
    s.open_example()
    assert not s.can_keep()
    read(folders[9101])
    assert s.summary()["series"].tolist() == [9101]


def test_choices_of_older_versions_get_the_standard_ends(folders):
    read(folders[9101])
    assert s.gates("spec", 9101).include_stop
    old = json.loads(s.choices())
    del old["end_rule"]
    s.use_choices(json.dumps({**old, "include_stop": False}))
    assert s.gates("spec", 9101).include_stop
    s.put("include_stop", False)
    s.use_choices(s.choices())
    assert not s.gates("spec", 9101).include_stop


def test_own_electrodes_reach_the_length_table(folders):
    read(folders[9107])
    s.put("trap", "Mark III")
    s.use_trap()
    s.put("electrode_mm", 21.0)
    s.put("spacer_mm", 3.0)
    s.fill_lengths()
    s.put("length_source", "table")
    assert s.summary()["trap_length_cm"][0] == pytest.approx(9 * 2.4)
    s.put("trap", "Mark II")
    s.use_trap()
    s.put("electrode_mm", 21.0)
    s.fill_lengths()
    assert s.summary()["trap_length_cm"][0] == pytest.approx(19.4335)


@pytest.mark.parametrize(("trap", "count", "mirror"), [
    ("Mark II", 9, [13, 14, 15]), ("Mark II", 3, [7, 8, 9]), ("Mark II", 10, [14, 15, 16]),
    ("Mark III", 8, [11, 12]), ("Mark II", np.nan, [])])
def test_colors_of_the_trap_drawing(trap, count, mirror):
    """Door first, then the grounded electrodes, then as many mirror electrodes as in the door."""
    kind = TRAPS[trap]
    fig = proton_trap(kind.table(), trap, "", count, kind.door + 1, kind.door, 10.0)
    boxes = [q for q in fig.layout.shapes if q.y0 == 0.62]
    colors = [q.fillcolor for q in boxes]
    assert len(boxes) == kind.electrodes
    door, center = list(range(1, kind.door + 1)), []
    if np.isfinite(count):
        center = list(range(kind.door + 1, kind.door + 1 + int(count)))
    else:
        door = []
    for number, color in enumerate(colors, start=1):
        want = ("#d95f02" if number in door else "#1239b5" if number in center
                else "#8e3bb0" if number in mirror else "#b9bfc8")
        assert color == want, number
    assert boxes[1].x0 == pytest.approx(boxes[0].x1 + kind.table()["spacer_mm"][0] / 10)
