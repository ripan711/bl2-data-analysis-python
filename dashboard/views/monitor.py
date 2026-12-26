import panels
import plots as p
import state as s
import streamlit as st

from bl2proton import figures as F
from bl2proton.io import read_system_file, scan_folder
from bl2proton.monitor import monitor_total

st.title("Neutron monitor")
panels.need_neutrons()
names = {"all": "All series", "one": "Series on screen"}
a, b = st.columns([1, 1])
with a:
    s.control(st.radio, "Show", "monitor_show", "all", options=names, format_func=names.get,
              horizontal=True)
with b:
    s.control(
        st.number_input, "Background length / post-triton length", "post_scale", 1.0,
        min_value=0.0, max_value=5.0, step=0.05, format="%.2f",
        help="The counts above the tritons, times this number, are the background under the "
             "alphas and tritons. The standard analysis uses 1.",
    )
table = p.monitor_table()
if table.empty:
    st.info("All runs are switched off, or this series has no neutron files.")
    st.stop()
total, sd = monitor_total(table, float(s.get("post_scale")))
cells = st.columns(4)
cells[0].metric("Alphas + tritons", f"{total:,.0f} ± {sd:,.0f}")
cells[1].metric("Alphas", f"{table['alpha'].sum():,}")
cells[2].metric("Tritons", f"{table['triton'].sum():,}")
cells[3].metric("Runs to look at", table.loc[table["review"], ["series", "run"]]
                .drop_duplicates().shape[0])
view = panels.pick_view("monitor", {
    "ratio": "Alpha to triton ratio", "rate": "Rate of each run", "regions": "Thresholds",
    "ways": "Three ways to count", "inside": "Inside one run", "protons": "Protons and neutrons"})
if view == "ratio":
    p.draw("alpha_triton")
    st.caption(
        "The alpha and triton come from the same reaction, so their ratio should stay at one. A "
        "red cross marks a detector whose two counts differ by more than three standard "
        "deviations. With hundreds of runs a few crosses are expected."
    )
    p.draw("monitor_pulls")
elif view == "rate":
    p.draw("monitor_rates", "Type the trapping time on the Series and trap page first.")
elif view == "regions":
    p.draw("monitor_regions")
    st.caption("Each detector counts the pulses above four thresholds. The differences give the "
               "noise below the alphas, the alphas, the tritons and the background above them.")
elif view == "ways":
    p.draw("neutron_ways")
    st.caption("Each neutron capture gives one alpha and one triton. Two times the alphas, two "
               "times the tritons and their sum should therefore agree.")
elif view == "inside":
    runs = p.history_runs()
    if runs.empty:
        st.info("The neutron files of this series are not on this computer. Read them on the "
                "Read files page to see the rate inside a run.")
    else:
        numbers = [int(v) for v in runs["run"]]
        s.control(st.selectbox, f"Run of series {s.active_series()}", "history_run", numbers[0],
                  options=numbers)
        p.draw("monitor_inside_run", "Type the trapping time on the Series and trap page first.")
else:
    p.draw("proton_neutron_rates",
           "This plot needs proton files, neutron files and the trapping time of the series.")
    if s.has_protons():
        st.caption("Both rates follow the beam, so the points should lie on a line through zero. "
                   "Its slope is the rate ratio of the series.")
st.subheader("Counts of each run and detector")
st.dataframe(
    table[["series", "run", "detector", "openings", "c1", "c2", "c3", "c4", "pre_alpha", "alpha",
           "triton", "post_triton", "ratio", "ratio_sd", "sigmas", "monitor", "monitor_sd",
           "review"]].round(4),
    hide_index=True, width="stretch", height=300,
    column_config={
        "series": st.column_config.NumberColumn("Series", format="%d"),
        "run": "Run", "detector": "Detector", "openings": "Openings",
        "pre_alpha": "Below the alphas", "alpha": "Alphas",
        "triton": "Tritons", "post_triton": "Above the tritons",
        "c1": "Above 1", "c2": "Above 2", "c3": "Above 3", "c4": "Above 4",
        "ratio": "α / t", "ratio_sd": "±", "sigmas": "(α − t) / σ",
        "monitor": "α + t", "monitor_sd": "± ", "review": "Look at",
    },
)
st.page_link("views/tables.py", label="Download this table on the Tables page",
             icon=":material/table_view:")



def system_files():
    """The folder is searched once, because a large drive can be slow."""
    try:
        found = scan_folder(s.data().folder)
    except (ValueError, OSError):
        return None
    return found[found["type"] == 4]


files = s._cached(("system files", s.data().folder), system_files)
if files is not None:
    files = files[files["series"] == s.active_series()]
if files is not None and len(files):
    st.subheader("System readings")
    run = s.control(st.selectbox, "Run", "system_run", int(files["run"].iloc[0]),
                    options=[int(v) for v in files["run"]])
    try:
        readings = read_system_file(files.loc[files["run"] == run, "path"].iloc[0])
    except (ValueError, OSError) as error:
        st.error(str(error))
    else:
        columns = [c for c in readings.columns if c != "time_utc"]
        chosen = s.control(st.multiselect, "Readings", "system_columns", columns[:3],
                           options=columns, to=list)
        if chosen:
            p.show(F.system_readings(readings, chosen, f"Series {s.active_series()}, run {run}"),
                   "system", "system_readings")
