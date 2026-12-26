import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import panels
import state as s
import streamlit as st

from bl2proton import places
from bl2proton.io import (
    FILE_TYPES,
    NEUTRON_TYPE,
    PROTON_TYPE,
    choose_numbers,
    pair_runs,
    parse_name,
    scan_folder,
)
from bl2proton.process import READ
from bl2proton.settings import GAUSS, METHOD_NAMES, METHODS, SPEC, TRAP
from bl2proton.synthetic import Truth, write_measurement
from bl2proton.tables import WRITERS

# Time for one event on an ordinary laptop, in ms.
SPEED = {SPEC: 0.04, GAUSS: 0.77, TRAP: 0.14}
PLACES = {places.COMPUTER: "This computer", places.EXTERNAL: "External drive",
          places.GOOGLE: "Google Drive", "upload": "Drop files here"}
CHOOSER = (
    "import sys, tkinter as t, tkinter.filedialog as f; r = t.Tk(); r.withdraw(); "
    "r.attributes('-topmost', True); print(f.askdirectory(title='Folder with the .dat files', "
    "initialdir=sys.argv[1]))"
)
NO_DRIVE = {
    places.EXTERNAL: "No external drive is connected. Connect it and press **Look again**. A drive "
                     "in an unusual place can be opened with its path above.",
    places.GOOGLE: "I cannot find Google Drive on this computer. Install **Google Drive for "
                   "desktop** from Google, sign in there and keep its setting **Stream files**. "
                   "Then press **Look again**. The files stay on Google Drive and come to this "
                   "computer one by one while they are read.",
}


def here(place: str) -> str:
    """Folder on screen in the folder list of one place."""
    tops = places.roots(place)
    if not tops:
        return ""
    now = s.get(f"at:{place}", "")
    if not now or not Path(now).is_dir():
        now = str(tops[0])
        if place == places.GOOGLE and (tops[0] / "My Drive").is_dir():
            now = str(tops[0] / "My Drive")
    return now


def step_into(place: str, key: str) -> None:
    chosen = st.session_state[key]
    if chosen:
        s.put(f"at:{place}", str(Path(here(place)) / chosen))


def folder_list(place: str) -> None:
    """Go through the folders of one place without leaving the page."""
    tops = places.roots(place)
    if not tops:
        st.info(NO_DRIVE.get(place, "The home folder cannot be opened."),
                icon=":material/info:")
        return
    now = Path(here(place))
    top = next((t for t in tops if now == t or t in now.parents), None)
    with st.container(border=True):
        if len(tops) > 1:
            names = [str(t) for t in tops]
            pick = f"w:top:{place}"
            st.session_state[pick] = str(top or tops[0])
            st.radio("Drive" if place == places.EXTERNAL else "Account", names, key=pick,
                     format_func=lambda t: places.name_of(Path(t)), horizontal=True,
                     on_change=lambda: s.put(f"at:{place}", st.session_state[pick]))
        inside = [p.name for p in places.folders(now)]
        try:
            files = sum(parse_name(p.name) is not None for p in now.iterdir())
        except OSError:
            files = 0
        shown = places.name_of(top) + str(now)[len(str(top)):] if top else str(now)
        st.markdown(f":material/folder_open: **{shown}**  \n{files:,} BL2 files directly in this "
                    f"folder, {len(inside)} folders inside")
        a, b, c = st.columns([3.4, 0.8, 1.8], vertical_alignment="bottom")
        key = f"w:into:{place}:{now}"
        with a:
            st.selectbox("Open a folder inside", inside, index=None, key=key,
                         placeholder="Choose a folder" if inside else "No folders inside",
                         on_change=step_into, args=(place, key), disabled=not inside)
        b.button("Up", key="folder_up", width="stretch", icon=":material/arrow_upward:",
                 disabled=now == top or now.parent == now, on_click=s.put,
                 args=(f"at:{place}", str(now.parent)))
        c.button("Use this folder", key="use_folder", type="primary", width="stretch",
                 on_click=s.put, args=("folder", str(now)))


def browse(name: str, start: str = "") -> None:
    """Open the folder window of the computer. It needs a screen and tkinter."""
    try:
        made = subprocess.run([sys.executable, "-c", CHOOSER, start], capture_output=True,
                              text=True, timeout=300, check=True)
    except (subprocess.SubprocessError, OSError):
        s.put("browse_error", True)
        return
    s.put("browse_error", False)
    if made.stdout.strip():
        s.put(name, made.stdout.strip())


def keep_uploads(sent) -> Path:
    """Copy the dropped files to a temporary folder, with their own names."""
    if "upload_folder" not in st.session_state:
        st.session_state["upload_folder"] = tempfile.mkdtemp(prefix="bl2_files_")
    folder = Path(st.session_state["upload_folder"])
    wanted = {Path(f.name).name: f for f in sent}
    for old in folder.iterdir():
        if old.name not in wanted:
            old.unlink()
    for name, f in wanted.items():
        place = folder / name
        if not place.exists() or place.stat().st_size != f.size:
            place.write_bytes(f.getbuffer())
    return folder


def find_files(folder: Path | str, proton: int, neutron: int, fresh: bool) -> pd.DataFrame:
    """List the files. A large folder is searched once and then remembered."""
    key = (str(folder), proton, neutron)
    known = st.session_state.get("found_files")
    if fresh or known is None or known[0] != key:
        st.session_state["found_files"] = (key, scan_folder(folder, proton, neutron))
    return st.session_state["found_files"][1]


def words(seconds: float) -> str:
    if seconds < 10:
        return "a few seconds"
    return f"about {seconds:.0f} s" if seconds < 90 else f"about {seconds / 60:.0f} min"


st.title("Read files")
if s.online():
    st.info("This online version shows the synthetic data and does not take other files. The "
            "program on your own computer reads any series from a folder, an external drive or "
            "Google Drive.")
    st.link_button("Get the program on GitHub", s.REPOSITORY, icon=":material/download:")
    picture = s.ROOT / "docs" / "images" / "dashboard_files.png"
    if picture.exists():
        st.image(str(picture), caption="This page on your own computer")
    st.stop()
if s.get("read_message"):
    st.success(s.get("read_message"))
    a, b, c, _ = st.columns([1.3, 1.3, 1.1, 2])
    a.page_link("views/series.py", label="Series and trap",
                icon=":material/table_rows:")
    b.page_link("views/tables.py", label="Tables of events and runs", icon=":material/table_view:")
    c.page_link("views/overview.py", label="Overview", icon=":material/home:")

if s.data() is not None and s.data().left_out is not None and len(s.data().left_out):
    with st.expander(f"{len(s.data().left_out)} damaged run(s) are not in the analysis",
                     icon=":material/warning:", expanded=True):
        st.dataframe(s.data().left_out, hide_index=True, width="stretch", column_config={
            "series": st.column_config.NumberColumn("Series", format="%d"), "run": "Run",
            "reason": st.column_config.TextColumn("Reason", width="large")})

tab_open, tab_saved, tab_make = st.tabs(
    ["Read measurement files", "Open a saved analysis", "Make artificial data"]
)

with tab_open:
    st.markdown("**1. Where the files are**")
    place = s.control(st.radio, "Files", "place", places.COMPUTER, options=PLACES,
                      format_func=PLACES.get, horizontal=True, label_visibility="collapsed")
    folder, fresh, sent = None, False, []
    if place != "upload":
        a, b, c = st.columns([6, 1, 1], vertical_alignment="bottom")
        with a:
            folder = s.control(
                st.text_input, "Folder with the .dat files", "folder", str(s.EXAMPLE / "files"),
                help="Folders inside this one are searched too.")
        b.button("Browse", on_click=browse, args=("folder", here(place)), width="stretch",
                 key="browse", help="Opens the folder window of your computer.")
        fresh = c.button("Look again", width="stretch", key="look_again",
                         help="Search the folder again, for example while a series is running.")
        if s.get("browse_error"):
            st.caption("The folder window could not open here. Use the folder list below or paste "
                       "the path.")
        if place == places.COMPUTER:
            with st.expander("Look through the folders of this computer",
                             icon=":material/folder:"):
                folder_list(place)
        else:
            folder_list(place)
        if places.is_cloud(folder):
            st.caption("This folder is on Google Drive. The list needs only the names and sizes. "
                       "The first reading is as slow as the internet connection.")
    else:
        sent = st.file_uploader(
            "Proton and neutron files, with their names from the DAQ", type=["dat"],
            accept_multiple_files=True, key="uploads",
            help="You can also drop a series.csv table on the Series and trap page later.")
        wrong = [f.name for f in sent if parse_name(f.name) is None]
        if wrong:
            st.warning("Left out, because the name is not like s_0900_r_000017_1.dat: "
                       + ", ".join(wrong[:5]))
        if sent:
            folder = keep_uploads(sent)

    st.markdown("**2. File types**")
    a, b, c = st.columns([1, 1, 1.6])
    with a:
        proton = int(s.control(
            st.number_input, "Proton files end with _", "proton_type", PROTON_TYPE, min_value=0,
            max_value=99, step=1,
            help="_1 holds the waveforms above the DAQ threshold, which my dissertation uses. "
                 "_5 holds the waveforms of every trap opening."))
    with b:
        neutron = int(s.control(
            st.number_input, "Neutron files end with _", "neutron_type", NEUTRON_TYPE,
            min_value=0, max_value=99, step=1,
            help="_6 holds the running counts of the alphas and tritons, 22 channels."))
    with c:
        what = s.control(st.radio, "Read", "what", "both", options=READ, format_func=READ.get,
                         horizontal=True)

    files = None
    if folder == str(s.EXAMPLE / "files") and not s.has_example():
        st.info("Choose the folder with your files above. The synthetic data can be made on the "
                "Overview page.")
    elif folder is not None:
        try:
            files = find_files(folder, proton, neutron, fresh or bool(sent))
        except (ValueError, OSError) as error:
            st.error(str(error))
    if files is not None and files.empty:
        st.warning("There are no files named like s_0900_r_000017_1.dat in this folder.")
        files = None
    if files is not None:
        kinds = files.groupby("type").agg(files=("file", "size"), mb=("megabytes", "sum"))
        st.dataframe(
            pd.DataFrame({
                "Type": [f"_{k}" for k in kinds.index],
                "Contents": [FILE_TYPES.get(k, "Not in the standard list") for k in kinds.index],
                "Files": kinds["files"], "Size (MB)": kinds["mb"].round(1),
                "Used as": ["Protons" if k == proton and what != "neutron" else "Neutrons"
                            if k == neutron and what != "proton" else "" for k in kinds.index],
            }), hide_index=True, width="stretch")
        bad = files[(files["problem"] != "") & files["type"].isin([proton, neutron])]
        if len(bad):
            with st.expander(f"{len(bad)} file(s) will be left out", icon=":material/warning:"):
                st.dataframe(bad[["file", "problem", "path"]], hide_index=True, width="stretch")

        st.markdown("**3. Series and runs**")
        pairs = pair_runs(files, proton, neutron)
        want = {"both": ["both files"], "proton": ["both files", "no neutron file"],
                "neutron": ["both files", "no proton file"]}[what]
        numbers = sorted(int(v) for v in pairs["series"].unique())
        kept = [v for v in s.get("picked", numbers) if v in numbers]
        s.put("picked", kept or numbers)
        a, b, c = st.columns([2, 1.4, 1])
        with a:
            picked = s.control(st.multiselect, "Series", "picked", numbers, options=numbers,
                               to=lambda v: [x for x in v if x in numbers])
        with b:
            text = s.control(st.text_input, "Runs", "run_text", "",
                             placeholder="All, or for example 1-50, 60, 75-80")
        with c:
            most = int(s.control(st.number_input, "At most this many runs of each series",
                                 "run_limit", 0, min_value=0, step=1, help="0 reads all runs."))
        try:
            wanted = choose_numbers(text, pairs["run"].unique())
        except ValueError as error:
            st.error(str(error))
            wanted = set()
        table = pairs[pairs["series"].isin(picked) & pairs["run"].isin(wanted)]
        ready = table["status"].isin(want)
        lost = int((~ready).sum())
        rank = table[ready].groupby("series").cumcount()
        table = table.assign(use=False)
        table.loc[rank.index[rank < most] if most else rank.index, "use"] = True
        marks = table[["use", "series", "run", "status", "proton_file", "proton_records",
                       "neutron_file", "neutron_records"]].reset_index(drop=True)
        with st.expander(f"Runs one by one ({len(marks)} in the table)"):
            st.caption("Clear a box to leave a run out. A run without a file that is needed "
                       "cannot be read.")
            key = ("runs", str(folder), proton, neutron, what, tuple(picked), text, most,
                   len(files))
            marks = st.data_editor(
                marks, key=f"pairs:{hash(key)}", hide_index=True, width="stretch", height=330,
                disabled=[c for c in marks if c != "use"],
                column_config={
                    "use": st.column_config.CheckboxColumn("Read"),
                    "series": st.column_config.NumberColumn("Series", format="%d"),
                    "run": st.column_config.NumberColumn("Run", format="%d"),
                    "status": "Files", "proton_file": "Proton file",
                    "neutron_file": "Neutron file",
                    "proton_records": st.column_config.NumberColumn("Events", format="localized"),
                    "neutron_records": st.column_config.NumberColumn("Trap openings",
                                                                     format="localized"),
                })
        go = marks[marks["use"] & marks["status"].isin(want)]
        chosen = {(int(a), int(b)) for a, b in zip(go["series"], go["run"], strict=True)}
        events = int(go["proton_records"].fillna(0).sum()) if what != "neutron" else 0
        cells = st.columns(4)
        cells[0].metric("Proton files", len(go) if what != "neutron" else 0)
        cells[1].metric("Neutron files", int(go["neutron_file"].notna().sum())
                        if what != "proton" else 0)
        cells[2].metric("Series", go["series"].nunique())
        cells[3].metric("Waveform pairs", f"{events:,}")
        if lost and what == "both":
            st.caption(f"{lost} run(s) have only one of the two files. For the lifetime each run "
                       "needs both, so they are left out.")

        extraction = tuple(s.get("extraction", METHODS))
        if what != "neutron":
            st.markdown("**4. Methods for the energy and time**")
            extraction = tuple(s.control(
                st.multiselect, "Methods", "extraction", list(METHODS), options=METHODS,
                format_func=METHOD_NAMES.get, to=list, label_visibility="collapsed"))
            extraction = tuple(m for m in METHODS if m in extraction)
            if extraction:
                times = {m: events * SPEED[m] / 1e3 for m in extraction}
                st.caption("Time on an ordinary laptop: " + ", ".join(
                    f"{words(t)} for the {METHOD_NAMES[m].lower().replace('gaussian', 'Gaussian')}"
                    for m, t in times.items())
                    + ". A method that you leave out now can be added later.")
            else:
                st.warning("Choose at least one method.")
        st.markdown(f"**{5 if what != 'neutron' else 4}. Save after reading**")
        a, b = st.columns([1.6, 1])
        with a:
            save = s.control(
                st.toggle, "Save the analysis and the series summary after reading", "autosave",
                True, help="Each reading gets its own folder, so nothing is written over.")
            s.control(st.text_input, "Folder", "save_folder", s.default_save_folder(),
                      disabled=not save)
        with b:
            s.control(st.multiselect, "Tables with every event", "save_formats", ["csv"],
                      options=list(WRITERS), format_func=lambda k: WRITERS[k][0], to=list,
                      disabled=not save or what == "neutron")
        keep = False
        if s.can_keep():
            here = ", ".join(str(int(v)) for v in s.series_info()["series"])
            keep = s.control(
                st.toggle, "Keep the series that are already read, and add the new ones",
                "keep_series", True,
                help="A series that is read again replaces its old version. Switch this off to "
                     "start again with the new files only.")
            st.caption(f"Already read: series {here}")
        if st.button("Read the files", type="primary", key="extract", icon=":material/play_arrow:",
                     disabled=not chosen or not (extraction or what == "neutron")):
            bar = st.progress(0.0, text="Reading the neutron files")
            try:
                base = Path(folder).expanduser()
                s.load_files(files, base, extraction or METHODS, what, proton, neutron, chosen,
                             progress=lambda i, n, name: bar.progress(i / max(n, 1), text=name),
                             keep=keep)
            except (ValueError, OSError) as error:
                st.error(str(error))
            else:
                d = s.data()
                said = (f"Read {len(chosen)} runs in {words(d.seconds)}"
                        + (f", {len(d.events):,} events" if len(d.events) else "") + ".")
                if d.left_out is not None and len(d.left_out):
                    said += f" {len(d.left_out)} damaged run(s) were left out, see below."
                if save:
                    bar.progress(1.0, text="Saving the tables")
                    try:
                        where = s.save_everything(s.get("save_folder"), s.get("save_formats"))
                        said += f" Saved in {where}"
                        st.session_state["saved_to"] = where
                    except OSError as error:
                        said += f" It could not be saved: {error}"
                s.put("read_message", said)
                st.rerun()

    d = s.data()
    if s.has_protons():
        more = [m for m in METHODS if m not in s.methods()]
        if more and not s.missing_files():
            st.divider()
            st.markdown("**Add a method to the events that are already read**")
            a, b = st.columns([3, 1], vertical_alignment="bottom")
            with a:
                add = st.multiselect("Method", more, more, format_func=METHOD_NAMES.get,
                                     key="more_methods", label_visibility="collapsed")
            if b.button("Add", key="add_methods", disabled=not add or s.is_stale(),
                        width="stretch"):
                bar = st.progress(0.0)
                try:
                    s.extract_more(tuple(add), lambda i, n, name: bar.progress(
                        i / max(n, 1), text=name))
                except (ValueError, OSError) as error:
                    st.error(str(error))
                else:
                    s.put("read_message", "Added " + ", ".join(
                        METHOD_NAMES[m] for m in add) + ".")
                    st.rerun()

with tab_saved:
    st.markdown("Open a folder that this program saved. The waveform files are not needed.")
    a, b, c = st.columns([6, 1, 1], vertical_alignment="bottom")
    with a:
        s.control(st.text_input, "Folder of the saved analysis", "saved_folder", "")
    b.button("Browse", on_click=browse, args=("saved_folder",), width="stretch",
             key="browse_saved")
    if c.button("Open", key="open_saved", disabled=not s.get("saved_folder"), width="stretch",
                type="primary"):
        try:
            s.open_saved(s.get("saved_folder"))
        except (ValueError, OSError, KeyError) as error:
            st.error(f"Could not open it. {error}")
        else:
            s.put("read_message", f"Opened {s.get('saved_folder')}")
            st.session_state["saved_to"] = s.get("saved_folder")
            st.rerun()
    panels.example_button("open_example", own_files=False)

with tab_make:
    st.markdown(
        "This writes artificial files in the format of the experiment. The lifetime below goes "
        "into the generator, so the fit should give it back within its error."
    )
    a, b, c = st.columns(3)
    with a:
        lifetime = s.control(st.number_input, "Neutron lifetime (s)", "make:lifetime", 887.7,
                             min_value=100.0, max_value=3000.0, format="%.1f")
    with b:
        runs = s.control(st.number_input, "Runs for each trap length", "make:runs", 6,
                         min_value=1, max_value=200)
    with c:
        seed = s.control(st.number_input, "Random seed", "make:seed", 7, min_value=0,
                         max_value=999_999)
    lengths = s.control(st.multiselect, "Central electrodes", "make:lengths",
                        [3, 4, 5, 6, 7, 8, 9], options=list(range(2, 11)), to=list)
    s.control(st.text_input, "Write to", "make:folder",
              str(Path(tempfile.gettempdir()) / "bl2_artificial"))
    st.caption(f"About {3.9 * runs * len(lengths):,.0f} MB.")
    if st.button("Write the files and open them", type="primary", key="make",
                 disabled=len(lengths) < 2):
        target = Path(s.get("make:folder")).expanduser()
        if target.exists() and any(target.iterdir()) and not (target / "generator.json").exists():
            st.error("This folder has other files in it. Choose an empty folder.")
            st.stop()
        for old in target.rglob("s_*_r_*.dat") if target.exists() else ():
            old.unlink()
        bar = st.progress(0.0)
        try:
            write_measurement(target, tuple(sorted(lengths)), int(runs), seed=int(seed),
                              truth=Truth(lifetime_s=float(lifetime)),
                              progress=lambda i, n, name: bar.progress(0.6 * i / n, text=name))
            s.put("trap", "Mark II")
            s.use_trap()
            s.load_files(scan_folder(target), target, tuple(s.get("extraction") or METHODS),
                         progress=lambda i, n, name: bar.progress(0.6 + 0.4 * i / max(n, 1),
                                                                  text=name))
        except (ValueError, OSError) as error:
            st.error(str(error))
        else:
            s.put("folder", str(target))
            s.put("read_message", f"Wrote and read {len(s.data().runs)} artificial runs.")
            st.rerun()
