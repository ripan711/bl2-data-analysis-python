import panels
import plots as p
import state as s
import streamlit as st

from bl2proton.settings import METHOD_NAMES

st.title("Spectra")
panels.need_protons()
panels.windows_panel()
panels.need_gates()
panels.warn_every_opening()
series, m = s.active_series(), s.method()
a, b = st.columns([4.6, 1.2])
with a:
    view = panels.pick_view("spectra", {
        "map": "Energy and time", "three": "3-D view", "time": "Arrival time", "energy": "Energy",
        "peaks": "Proton peaks", "length": "Trap lengths", "methods": "Methods"})
with b:
    panels.axes_panel(near=True)

if view == "map":
    panels.map_style()
    p.draw("energy_time_map")
    if s.get("map_style") == "sides":
        st.caption("The two side plots add up the rows and the columns of the map. They use a "
                   "logarithmic scale.")
elif view == "three":
    p.draw("energy_time_surface")
elif view == "time":
    p.draw("timing_spectrum")
    c = s.count(m, series).total
    st.caption(
        f"{c['signal']:,} events in the signal window and {c['background']:,} in the background "
        f"window. The background is multiplied by {c['scale']:.4g} before it is subtracted."
    )
elif view == "energy":
    p.draw("energy_spectrum")
    peak = s.peak(m, series)
    if peak is not None:
        unit = s.energy_unit()
        st.caption(
            f"Single-proton peak at {unit.text(peak.center)} with a full width at half maximum "
            f"of {unit.text(peak.fwhm)}, or {100 * peak.fwhm / peak.center:.1f} %."
        )
elif view == "peaks":
    p.draw("peak_fits", "No proton peak was found in this series.")
    table = p.peak_table()
    if len(table):
        unit = s.energy_unit()
        first = table["center"].iloc[0]
        shown = table[["protons"]].assign(
            center=unit.show(table["center"]), center_sd=unit.show(table["center_sd"]),
            fwhm=2.3548 * unit.show(table["sigma"]), fwhm_sd=2.3548 * unit.show(table["sigma_sd"]),
            ratio=table["center"] / first, counts=table["counts"], chi2=table["chi2"],
            dof=table["dof"])
        st.dataframe(shown, hide_index=True, width="stretch", column_config={
            "protons": "Protons",
            "center": st.column_config.NumberColumn(f"Center ({unit.short})", format="%.3f"),
            "center_sd": st.column_config.NumberColumn("±", format="%.3f"),
            "fwhm": st.column_config.NumberColumn(f"FWHM ({unit.short})", format="%.3f"),
            "fwhm_sd": st.column_config.NumberColumn("± ", format="%.3f"),
            "ratio": st.column_config.NumberColumn("Center / first center", format="%.4f"),
            "counts": st.column_config.NumberColumn("Counts in the peak", format="%.0f"),
            "chi2": st.column_config.NumberColumn("χ²", format="%.1f"),
            "dof": "Degrees of freedom"})
        st.caption("Two protons that arrive together should give twice the energy of one. The "
                   "ratio column checks that the detector and the method are linear.")
elif view == "length":
    p.draw("spectra_by_length",
           "This plot needs neutron files and the trapping time of each series.")
elif len(s.methods()) < 2:
    st.info("Only one method was used for these events. Add another one on the Read files page.")
else:
    p.draw("three_methods")
    others = [k for k in s.methods() if k != m]
    s.control(st.radio, f"Compare {METHOD_NAMES[m]} with", "other", others[0], options=others,
              format_func=METHOD_NAMES.get, horizontal=True)
    left, right = st.columns(2, gap="medium")
    with left:
        p.draw("energy_two_methods")
    with right:
        p.draw("time_two_methods")
