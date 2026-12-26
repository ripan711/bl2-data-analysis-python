"""BL2 proton data analysis. Start with: streamlit run dashboard/app.py"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE, HERE.parent / "src"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import low_memory  # noqa: E402
import panels  # noqa: E402
import state as s  # noqa: E402
import streamlit as st  # noqa: E402

from bl2proton.settings import METHOD_NAMES, METHODS, SPEC  # noqa: E402
from bl2proton.units import KEV, MICRO  # noqa: E402

st.set_page_config(page_title="BL2 proton data analysis", page_icon="⚛️", layout="wide")
st.markdown(
    """
    <style>
    .stApp {background: #eef2f8;}
    .block-container {padding-top: 2.6rem; padding-bottom: 3rem; max-width: 1500px;}
    h1 {font-size: 1.9rem !important; padding-bottom: .2rem !important;}
    h2 {font-size: 1.3rem !important;}
    [data-testid="stMetric"] {border: 1px solid #d3d9e6; border-top: 3px solid #1239b5;
        border-radius: 6px; padding: .6rem .9rem; background: #fff;}
    [data-testid="stPlotlyChart"] {border: 1px solid #d3d9e6; border-radius: 8px;
        background: #fff; overflow: hidden; padding: 8px 0;}
    [data-testid="stExpander"] details {background: #fff;}
    [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
    [data-baseweb="input"] input {background: #fff;}
    .bl2-head {background: #0f2340; border-left: 8px solid #12a594; border-radius: 8px;
        padding: 14px 22px; color: #fff; display: flex; align-items: center; gap: 18px;
        flex-wrap: wrap;}
    .bl2-head b {font-size: 1.75rem; line-height: 1;}
    .bl2-head span {color: #b9c7dd; font-size: .95rem; line-height: 1.25;}
    .bl2-head i {margin-left: auto; font-style: normal; color: #dbe5f4; font-size: .92rem;
        text-align: right; line-height: 1.35;}
    .bl2-row {display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 10px; margin: 10px 0 2px 0;}
    .bl2-card {background: #fff; border: 1px solid #d3d9e6; border-left: 7px solid;
        border-radius: 8px; padding: 9px 14px;}
    .bl2-card small {display: block; color: #5d6b82; font-size: .74rem; font-weight: 600;
        letter-spacing: .03em; text-transform: uppercase;}
    .bl2-card strong {display: block; font-size: 1.5rem; line-height: 1.35;}
    .bl2-card em {font-style: normal; color: #5d6b82; font-size: .82rem;}
    [data-testid="stMetricValue"] {font-size: 1.45rem;}
    [class*="st-key-w-view"] [role="radiogroup"] {gap: 0; flex-wrap: wrap; row-gap: 6px;}
    [class*="st-key-w-view"] [role="radiogroup"] label {border: 1px solid #b9c0ce;
        margin: 0 0 0 -1px; padding: .38rem .95rem; background: #fff; cursor: pointer;}
    [class*="st-key-w-view"] [role="radiogroup"] label > div:first-child {display: none;}
    [class*="st-key-w-view"] [role="radiogroup"] label > div {padding: 0; margin: 0;}
    [class*="st-key-w-view"] [role="radiogroup"] label:has(input:checked) {
        background: #1239b5; border-color: #1239b5;}
    [class*="st-key-w-view"] [role="radiogroup"] label:has(input:checked) p {color: #fff;}
    [data-testid="stSidebar"] {border-right: 1px solid #d5d9e2;}
    </style>
    """,
    unsafe_allow_html=True,
)

pages = {
    "Data": [
        st.Page("views/overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("views/files.py", title="Read files", icon=":material/folder_open:"),
        st.Page("views/series.py", title="Series and trap", icon=":material/table_rows:"),
        st.Page("views/waveforms.py", title="Waveforms", icon=":material/show_chart:"),
        st.Page("views/extraction.py", title="Extraction settings", icon=":material/tune:"),
    ],
    "Analysis": [
        st.Page("views/spectra.py", title="Spectra", icon=":material/bar_chart:"),
        st.Page("views/protons.py", title="Proton count", icon=":material/calculate:"),
        st.Page("views/monitor.py", title="Neutron monitor", icon=":material/sensors:"),
        st.Page("views/deep.py", title="Deep count", icon=":material/troubleshoot:"),
        st.Page("views/stability.py", title="Stability checks", icon=":material/monitoring:"),
        st.Page("views/lifetime.py", title="Neutron lifetime", icon=":material/timer:"),
    ],
    "Tables and plots": [
        st.Page("views/tables.py", title="Tables", icon=":material/table_view:"),
        st.Page("views/editor.py", title="Plot editor", icon=":material/edit:"),
        st.Page("views/export.py", title="Save results", icon=":material/save:"),
        st.Page("views/calibration.py", title="Energy calibration", icon=":material/straighten:"),
    ],
}
page = st.navigation(pages, expanded=True)
d = s.data()
if d is None and s.online():
    panels.open_online()

with st.sidebar:
    s.control(
        st.radio, "**Energy and time from**", "method", SPEC, options=s.methods() or METHODS,
        format_func=METHOD_NAMES.get,
        help="Every plot, count and fit in the program uses this method.",
    )
    s.control(
        st.radio, "**Count protons from**", "counting", "poisson", options=s.COUNTING,
        format_func=s.COUNTING.get,
        help="The rate ratio and the lifetime use this count.",
    )
    if d is not None:
        numbers = [int(v) for v in s.series_info()["series"]]
        labels = {v: s.series_name(v, short=True).replace("Series ", "") for v in numbers}
        s.control(st.selectbox, "**Series on screen**", "series", numbers[-1], options=numbers,
                  format_func=labels.get)
    left, right = st.columns(2)
    with left:
        s.control(st.selectbox, "Energy axis", "energy_unit", KEV, options=s.ENERGY_NAMES,
                  format_func=s.ENERGY_NAMES.get)
    with right:
        s.control(st.selectbox, "Time axis", "time_unit", MICRO, options=s.TIME_NAMES,
                  format_func=s.TIME_NAMES.get,
                  help="µs and bins count from the trigger. Samples count from the start of the "
                       "waveform.")
    if d is not None:
        off = len(s.runs_off())
        protons = int((d.runs["file"] != "").sum())
        neutrons = int((d.runs["neutron_file"] != "").sum()) or d.monitor.groupby(
            ["series", "run"]).ngroups
        parts = [f"{len(s.series_info())} series"]
        if protons:
            parts.append(f"{protons} proton files (_{d.stream}), {len(d.events):,} events")
        if neutrons:
            parts.append(f"{neutrons} neutron files (_{d.neutron_type})")
        if off:
            parts.append(f"{off} run(s) switched off")
        st.caption("  \n".join(parts))
        if d.source:
            st.info("Artificial data. These are not measurements.")
    if s.online():
        st.link_button("Code on GitHub", s.REPOSITORY, icon=":material/code:", width="stretch")

line, cards = s.headline()
st.html(
    '<div class="bl2-head"><b>BL2</b><span>Proton and<br>neutron analysis</span>'
    f"<i>{line}</i></div>"
    + ('<div class="bl2-row">' + "".join(
        f'<div class="bl2-card" style="border-left-color:{tone}"><small>{name}</small>'
        f'<strong style="color:{tone}">{value}</strong><em>{more}</em></div>'
        for name, value, more, tone in cards) + "</div>" if cards else ""))

if s.is_stale():
    st.warning("The extraction settings have changed. The plots still show the old extraction.")
    missing = s.missing_files()
    if missing:
        st.info(f"The waveform files of {missing} runs cannot be found, so they cannot be "
                "extracted again. Read the waveform files on the Read files page to use the new "
                "settings.")
    elif st.button("Extract again with the new settings", type="primary", key="extract_again"):
        bar = st.progress(0.0)
        s.extract_again(lambda i, n, name: bar.progress(i / max(n, 1), text=name))
        st.rerun()

try:
    page.run()
finally:
    low_memory.give_memory_back()
