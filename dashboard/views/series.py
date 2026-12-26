import io

import pandas as pd
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton.settings import METHOD_NAMES
from bl2proton.trap import MARK_II, NONLINEARITY, TRAPS

st.title("Series and trap")
panels.need_data()

st.subheader("Trap")
a, b, c, d = st.columns([1.3, 1, 1, 1.7], gap="medium")
with a:
    trap = s.control(st.radio, "Trap", "trap", MARK_II.name, options=[*TRAPS, s.OTHER_TRAP],
                     after=s.use_trap)
with b:
    s.control(st.number_input, "Electrode length (mm)", "electrode_mm", MARK_II.electrode_mm,
              min_value=0.1, max_value=200.0, step=0.1, format="%.3f", after=s.fill_lengths)
    s.control(st.number_input, "Spacer length (mm)", "spacer_mm", MARK_II.spacer_mm,
              min_value=0.0, max_value=100.0, step=0.1, format="%.3f", after=s.fill_lengths)
with c:
    s.control(st.number_input, "Electrodes in the door", "door", MARK_II.door, min_value=0,
              max_value=10, step=1,
              help="The central trap starts at the next electrode. Three for the Mark II trap, "
                   "two for the Mark III trap.")
    with st.container():
        pitch = s.get("electrode_mm") + s.get("spacer_mm")
        st.metric("One electrode + one spacer", f"{pitch:.3f} mm")
with d:
    source = s.control(st.radio, "Length of the central trap", "length_source", "table",
                       options=s.LENGTHS, format_func=s.LENGTHS.get)
    s.control(st.toggle, "Correct for the trap nonlinearity", "nonlinearity", False,
              disabled=trap not in NONLINEARITY,
              help="Multiplies the proton to neutron ratio of each trap length by the factor from "
                   "the simulation in my dissertation, Tables 5.3 and 5.4.")
known = TRAPS.get(trap)
if known is None:
    st.caption("Type the lengths of your trap. They start with the values of the last trap.")
elif known.measured:
    st.caption("The table below holds the measured lengths from Table I of Nico et al., Phys. Rev. "
               "C 71, 055502 (2005). The nominal lengths are 18.6 mm and 3 mm. Choose the second "
               "way to use the two numbers above for every electrode.")
else:
    st.caption("The nominal lengths are 26.6 mm and 4.8 mm. The measured lengths of this trap are "
               "blinded, so type them into the table if you have them.")
with st.expander("Length of each electrode and spacer", expanded=False):
    version = st.session_state.get("lengths_version", 0)
    key = f"length_editor:{version}"
    if key not in st.session_state:
        st.session_state["lengths_base"] = s.length_table().copy()
    x, y = st.columns([1.4, 1])
    with x:
        lengths = st.data_editor(
            st.session_state["lengths_base"], key=key, hide_index=True, width="stretch",
            num_rows="dynamic", height=330,
            column_config={
                "electrode": st.column_config.NumberColumn("Electrode, from upstream",
                                                           min_value=1, step=1, format="%d"),
                "electrode_mm": st.column_config.NumberColumn("Electrode (mm)", min_value=0.0,
                                                              format="%.3f"),
                "spacer_mm": st.column_config.NumberColumn("Spacer behind it (mm)",
                                                           min_value=0.0, format="%.3f"),
            })
    clean = lengths.dropna(subset=["electrode"]).fillna(0.0)
    if not clean.equals(s.length_table()):
        s.put("lengths", clean)
        st.rerun()
    with y:
        if st.button("Fill with the lengths above", key="fill_lengths"):
            new = s.length_table().copy()
            new["electrode_mm"], new["spacer_mm"] = s.get("electrode_mm"), s.get("spacer_mm")
            s.put("lengths", new)
            st.session_state["lengths_version"] = version + 1
            st.rerun()
        if known is not None and st.button(f"Back to the {known.name} lengths", key="old_lengths"):
            s.put("lengths", known.table())
            st.session_state["lengths_version"] = version + 1
            st.rerun()

st.subheader("Series")
st.markdown(
    "Type the number of central electrodes and the trapping time of each series. The last "
    "columns are optional: another first electrode, your own trap length, your own factor for the "
    "ratio, and the value of a tested setting such as the mirror voltage."
)
version = st.session_state.get("series_version", 0)
key = f"series_editor:{s.data().token}:{version}"
if key not in st.session_state:
    st.session_state["series_base"] = s.series_info().copy()
edited = st.data_editor(
    st.session_state["series_base"], key=key, hide_index=True, width="stretch",
    disabled=["series"],
    column_config={
        "use": st.column_config.CheckboxColumn("Use in the fit"),
        "series": st.column_config.NumberColumn("Series", format="%d"),
        "electrodes": st.column_config.NumberColumn("Central electrodes", min_value=1,
                                                    max_value=40, step=1),
        "trap_ms": st.column_config.NumberColumn("Trapping time (ms)", min_value=0.001,
                                                 format="%g"),
        "first_electrode": st.column_config.NumberColumn("First electrode", min_value=1, step=1),
        "length_cm": st.column_config.NumberColumn("My trap length (cm)", min_value=0.1,
                                                   format="%.4f"),
        "factor": st.column_config.NumberColumn("My factor for the ratio", min_value=0.01,
                                                format="%.6f"),
        "setting": st.column_config.NumberColumn("Tested setting"),
        "note": st.column_config.TextColumn("Note"),
    })
if not edited.equals(s.series_info()):
    s.set_series_info(edited)
    st.rerun()
if len(edited) > 1:
    a, b, c = st.columns([1.2, 1.2, 3], vertical_alignment="bottom")
    with a:
        same = s.control(st.number_input, "Trapping time for all (ms)", "all_ms", 10.0,
                         min_value=0.001, format="%g")
    if b.button("Use for every series", key="set_all"):
        s.set_series_info(s.series_info().assign(trap_ms=float(same)))
        st.session_state["series_version"] = version + 1
        st.rerun()
sent = st.file_uploader("Or fill the table from a series.csv file", type=["csv"], key="series_csv",
                        help="Columns: series, electrodes, trap_ms and any other column above.")
if sent is not None and st.button("Use this table", key="use_series_csv"):
    try:
        table = pd.read_csv(io.BytesIO(sent.getvalue()))
        if "series" not in table:
            raise ValueError("The file has no column named series.")
        numbers = [int(v) for v in s.series_info()["series"]]
        st.session_state["series"] = s.tidy_series(table, numbers)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as error:
        st.error(f"This table cannot be used. {error}")
    else:
        st.session_state["series_version"] = version + 1
        st.rerun()

p.draw("proton_trap")

panels.need_gates()
st.subheader("Summary of each series")
summary = s.series_summary()
m = s.method()
have = s.has_protons()
shown = pd.DataFrame({
    "Series": summary["series"], "Trap length (cm)": summary["trap_length_cm"].round(4),
    "Factor": summary["ratio_factor"].round(6),
    "Proton files": summary["proton_files"], "Neutron files": summary["neutron_files"],
    "Runs with both": summary["runs_with_both"], "Trap openings": summary["trap_openings"],
    "Events": summary["events"],
})
if have:
    shown["Signal"] = summary[f"{m}_signal"]
    shown["Background"] = summary[f"{m}_background"]
    how = s.counting()
    shown["Protons"] = summary[f"{m}_{how}"].round(1)
    shown["± "] = summary[f"{m}_{how}_sd"].round(1)
    shown["Peak (keV)"] = summary[f"{m}_peak_kev"].round(2)
if "alpha_plus_triton" in summary:
    shown["α + t"] = summary["alpha_plus_triton"]
    if have:
        shown["Rate ratio (10⁻³)"] = (1e3 * summary[f"{m}_{how}_ratio"]).round(4)
        shown["±"] = (1e3 * summary[f"{m}_{how}_ratio_sd"]).round(4)
st.dataframe(shown, hide_index=True, width="stretch")
if have:
    st.caption(f"Protons and ratio from the {METHOD_NAMES[m]}. The saved summary holds all "
               "methods, both counts, the windows and the monitor counts of each detector.")
missing = summary["trapping_time_ms"].isna() | summary["central_electrodes"].isna()
if missing.any():
    st.warning("The lifetime needs the number of electrodes and the trapping time of series "
               + ", ".join(str(v) for v in summary.loc[missing, "series"]) + ".")
st.download_button("Download the full summary", summary.to_csv(index=False),
                   "series_summary.csv", "text/csv", icon=":material/download:")
folder = st.session_state.get("saved_to")
if folder:
    # The saved folder keeps up with the table above.
    mark = hash((summary.to_csv(index=False), s.series_info().to_csv(index=False)))
    if st.session_state.get("summary_mark") != mark:
        try:
            s.save_summary(folder)
            st.session_state["summary_mark"] = mark
        except OSError as error:
            st.caption(f"The summary could not be saved: {error}")
    st.caption(f"Also kept up to date in {folder}")

shown = s.active_series()
st.subheader(f"Runs of series {shown}")
st.markdown("Clear a box to leave a run out of every plot and count. **Series on screen** on the "
            "left changes the series.")
d = s.data()
wanted = ["series", "run", "records", "openings", "neutron_openings", "file"]
runs = d.runs.loc[d.runs["series"] == shown, wanted].reset_index(drop=True)
have = set(zip(d.monitor["series"], d.monitor["run"], strict=True))
pairs = [(int(a), int(b)) for a, b in zip(runs["series"], runs["run"], strict=True)]
runs.insert(0, "use", [k not in s.runs_off() for k in pairs])
runs["monitor"] = [k in have for k in pairs]
key = f"run_editor:{d.token}:{shown}"
if key not in st.session_state:
    st.session_state["run_base"] = runs
chosen = st.data_editor(
    st.session_state["run_base"], key=key, hide_index=True, width="stretch", height=320,
    disabled=[c for c in runs if c != "use"],
    column_config={
        "use": st.column_config.CheckboxColumn("Use"),
        "series": st.column_config.NumberColumn("Series", format="%d"),
        "run": st.column_config.NumberColumn("Run", format="%d"),
        "records": st.column_config.NumberColumn("Events", format="localized"),
        "openings": st.column_config.NumberColumn("Trap openings", format="localized"),
        "neutron_openings": st.column_config.NumberColumn("Openings in the neutron file",
                                                          format="localized"),
        "file": "Proton file",
        "monitor": st.column_config.CheckboxColumn("Neutron file"),
    })
off = {k for k in s.runs_off() if k[0] != shown} | {
    (int(a), int(b)) for a, b, use in
       zip(chosen["series"], chosen["run"], chosen["use"], strict=True) if not use}
if off != s.runs_off():
    st.session_state["runs_off"] = off
    st.rerun()
