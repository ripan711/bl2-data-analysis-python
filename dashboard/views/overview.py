import numpy as np
import panels
import plots as p
import state as s
import streamlit as st

st.title("BL2 proton data analysis")
st.markdown(
    "In BL2, protons from neutron decay are trapped, released and counted while the beam "
    "crosses a neutron monitor. This program reads the digitizer files, finds the energy and "
    "arrival time of each proton, counts the protons and the neutrons, and fits the neutron "
    "lifetime."
)
if s.data() is None:
    panels.example_button("overview_example")
    st.stop()

panels.need_gates()
m, how, series = s.method(), s.counting(), s.active_series()
cells = st.columns(4)
if s.has_protons():
    panels.warn_every_opening()
    row, peak, unit = s.result(m, series), s.peak(m, series), s.energy_unit()
    life, used, why = p.lifetime_parts()
    value, sd = row.ratio[how]
    cells[0].metric(
        "Proton / (α + t) rate",
        f"{1e3 * value:.3f} ± {1e3 * sd:.3f} × 10⁻³" if np.isfinite(value) else "not available")
    cells[1].metric("Single-proton peak", unit.text(peak.center) if peak else "not found",
                    help="Position of the peak in the energy spectrum without its background.")
    each = row.total["per_opening"]
    cells[2].metric("Protons in one trap opening", f"{each:.4f}" if np.isfinite(each) else "none")
    cells[3].metric("Trap length", f"{row.length:.3f} cm" if np.isfinite(row.length) else "missing")
    ranges = {"near": "Up to the counting range", "wide": "Full energy range"}
    a, b, c = st.columns([1.2, 1, 1.4])
    with a:
        s.control(st.radio, "Energy range of the map", "map_range", "near", options=ranges,
                  format_func=ranges.get)
    with b:
        panels.color_choice()
    with c:
        panels.map_style()
    p.draw("energy_time_map")
    left, right = st.columns(2, gap="large")
    with left:
        p.draw("proton_counting", height=560)
    with right:
        if used and life:
            p.draw("lifetime_fit", height=560)
        else:
            st.info(why)
    left, right = st.columns(2, gap="large")
    with left:
        p.draw("timing_spectrum", height=540)
    with right:
        if s.has_neutrons():
            p.draw("spectra_by_length", height=540)
        else:
            p.draw("energy_spectrum", height=540)
else:
    table = s.monitor()
    cells[0].metric("Neutron files", f"{table.groupby(['series', 'run']).ngroups:,}")
    cells[1].metric("Alphas", f"{table['alpha'].sum():,}")
    cells[2].metric("Tritons", f"{table['triton'].sum():,}")
    cells[3].metric("α / t", f"{table['alpha'].sum() / max(table['triton'].sum(), 1):.5f}")
    st.info("Only neutron files are loaded. Read the proton files of the same runs for the "
            "energy, the arrival time and the lifetime.")
if s.has_neutrons():
    p.draw("alpha_triton")

if s.has_protons():
    st.subheader("All series")
    table = s.results_table(m)
    if len(table):
        for key in ("poisson_ratio", "poisson_ratio_sd", "direct_ratio", "direct_ratio_sd"):
            table[key] *= 1e3
        st.dataframe(
            table[["series", "length_cm", "trap_ms", "openings", "signal", "background", how,
                   f"{how}_sd", "monitor", f"{how}_ratio", f"{how}_ratio_sd", "note"]],
            hide_index=True,
            width="stretch",
            column_config={
                "series": st.column_config.NumberColumn("Series", format="%d"),
                "length_cm": st.column_config.NumberColumn("Trap length (cm)", format="%.3f"),
                "trap_ms": st.column_config.NumberColumn("Trapping time (ms)", format="%g"),
                "openings": st.column_config.NumberColumn("Trap openings", format="localized"),
                "signal": st.column_config.NumberColumn("Signal window", format="localized"),
                "background": st.column_config.NumberColumn("Background window",
                                                            format="localized"),
                how: st.column_config.NumberColumn("Protons", format="%.1f"),
                f"{how}_sd": st.column_config.NumberColumn("±", format="%.1f"),
                "monitor": st.column_config.NumberColumn("α + t", format="localized"),
                f"{how}_ratio": st.column_config.NumberColumn("Rate ratio (10⁻³)",
                                                              format="%.4f"),
                f"{how}_ratio_sd": st.column_config.NumberColumn("± ", format="%.4f"),
                "note": "Remark",
            },
        )
    st.page_link("views/series.py", label="Change the trap, the lengths and the trapping times",
                 icon=":material/table_rows:")
