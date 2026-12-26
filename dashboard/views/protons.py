import numpy as np
import pandas as pd
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton.settings import METHOD_NAMES

st.title("Proton count")
panels.need_protons()
panels.windows_panel(expanded=True)
panels.need_gates()
panels.warn_every_opening()
panels.axes_panel(wide=False, time=False)

series, m, how = s.active_series(), s.method(), s.counting()
result = s.count(m, series)
c = result.total


def text(value: float, sd: float) -> str:
    return f"{value:,.1f} ± {sd:,.1f}" if np.isfinite(value) else "not available"


cells = st.columns(4)
cells[0].metric("Signal / background window", f"{c['signal']:,} / {c['background']:,}")
cells[1].metric("Net trap openings with protons", text(c["net"], c["net_sd"]))
cells[2].metric("Poisson corrected" + (" (in use)" if how == "poisson" else ""),
                text(c["poisson"], c["poisson_sd"]))
cells[3].metric("Direct count" + (" (in use)" if how == "direct" else ""),
                text(c["direct"], c["direct_sd"]))
if c["not_found"]:
    st.caption(f"{c['not_found']} of {c['events']:,} events have no {METHOD_NAMES[m]} result and "
               "are not counted. The Waveforms page can show them.")

p.draw("proton_counting")
left, right = st.columns(2, gap="large")
with left:
    p.draw("protons_per_opening", "There are no protons above the background in this series.")
with right:
    p.draw("counts_by_method", "This plot compares the methods, and only one was used here.")

tab_bands, tab_runs, tab_methods = st.tabs(["Bands", "Runs", "All methods"])
with tab_bands:
    unit = s.energy_unit()
    bands = result.bands.copy()
    if bands.empty:
        st.info("There are no proton bands.")
    else:
        bands["low"], bands["high"] = unit.show(bands["low"]), unit.show(bands["high"])
        st.dataframe(
            bands, hide_index=True, width="stretch",
            column_config={
                "protons": "Protons in one opening",
                "low": st.column_config.NumberColumn(f"From ({unit.short})", format="%.2f"),
                "high": st.column_config.NumberColumn(f"To ({unit.short})", format="%.2f"),
                "signal": "Signal window",
                "background": "Background window",
                "net": st.column_config.NumberColumn("Net openings", format="%.1f"),
                "net_sd": st.column_config.NumberColumn("±", format="%.1f"),
                "counted": st.column_config.NumberColumn("Protons counted", format="%.1f"),
            },
        )
with tab_runs:
    if s.has_neutrons():
        p.draw("ratio_by_run", "None of the runs in use has a neutron file.")
    st.dataframe(
        result.runs[["run", "events", "openings", "signal", "background", "net", "net_sd",
                     "poisson", "poisson_sd", "direct", "direct_sd"]].round(2),
        hide_index=True, width="stretch",
    )
with tab_methods:
    rows = []
    for k in s.methods():
        t = s.count(k, series).total
        rows.append({"Method": METHOD_NAMES[k], "Signal": t["signal"],
                     "Background": t["background"], "Net": t["net"], "Poisson": t["poisson"],
                     "Poisson ±": t["poisson_sd"], "Direct": t["direct"],
                     "Direct ±": t["direct_sd"], "Not found": t["not_found"]})
    st.dataframe(pd.DataFrame(rows).round(2), hide_index=True, width="stretch")
    st.caption("All methods see the same trap openings, so their errors are strongly correlated.")
