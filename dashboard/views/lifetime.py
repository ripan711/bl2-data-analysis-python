import numpy as np
import pandas as pd
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton import figures as F
from bl2proton.lifetime import Deposit
from bl2proton.settings import METHOD_NAMES

# Effects that are not in the program. Table 3.1 of my dissertation and Table IV
# of Nico et al. (2005) list the values of the first measurement.
EFFECTS = ("Absorption of neutrons by ⁶Li", "Neutron beam profile", "Neutron beam halo",
           "Absorption of neutrons by the Si substrate", "Scattering by the Si substrate",
           "Trap nonlinearity", "Proton backscattering", "Neutron counting dead time")

st.title("Neutron lifetime")
panels.need_protons()
panels.need_neutrons()
panels.need_gates()
panels.warn_every_opening()
base = Deposit()
with st.expander("Timing and neutron monitor values", icon=":material/edit:"):
    a, b, c = st.columns(3, gap="large")
    with a:
        st.markdown("**Trap opening**")
        s.control(st.number_input, "Added to the trapping time (µs)", "proton_extra", 94.0,
                  step=1.0, format="%.1f",
                  help="Protons are also stored while the door opens and while they are counted.")
        s.control(st.number_input, "Added to the monitor time (µs)", "monitor_extra", 200.0,
                  step=1.0, format="%.1f")
    with b:
        st.markdown("**⁶LiF deposit**")

        def fill():
            value, error = s.DEPOSITS.get(s.get("deposit"), (None, None))
            if value:
                s.put("density", value)
                s.put("density_sd", error if error is not None else 0.0)

        chosen = s.control(st.selectbox, "Deposit", "deposit", "40-H6",
                           options=[*s.DEPOSITS, "Another one"], after=fill)
        if s.DEPOSITS.get(chosen, (0, 0))[1] is None:
            st.caption("I have no uncertainty for this deposit. Type it below.")
        s.control(st.number_input, "Areal density (µg/cm²)", "density", base.density,
                  min_value=0.1, step=0.01, format="%.3f")
        s.control(st.number_input, "Its uncertainty", "density_sd", base.density_sd,
                  min_value=0.0, step=0.01, format="%.3f")
    with c:
        st.markdown("**Solid angle of the four detectors**")
        s.control(st.number_input, "Ω / 4π (10⁻³)", "solid", base.solid_angle * 1e3,
                  min_value=0.001, step=0.001, format="%.4f")
        s.control(st.number_input, "Its uncertainty (10⁻³)", "solid_sd",
                  base.solid_angle_sd * 1e3, min_value=0.0, step=0.001, format="%.4f")

m, how = s.method(), s.counting()
way = "sum of the length table" if s.get("length_source", "table") == "table" else (
    f"{s.get('electrode_mm', 18.6):g} mm electrode + {s.get('spacer_mm', 3.0):g} mm spacer")
a, b = st.columns([3, 1.3], vertical_alignment="center")
a.markdown(f"Trap: **{s.trap()}**, length from the **{way}**, nonlinearity factor "
           f"**{'on' if s.get('nonlinearity') else 'off'}**.")
b.page_link("views/series.py", label="Change trap, lengths and times",
            icon=":material/table_rows:")
tab_fit, tab_methods, tab_test = st.tabs(
    ["Fit against trap length", "Compare the methods", "Systematic test"]
)
with tab_fit:
    life, used, why = p.lifetime_parts()
    if why:
        st.warning(why)
    if life is not None:
        cells = st.columns(4)
        cells[0].metric("Neutron lifetime", f"{life.seconds:.1f} ± {life.sd:.1f} s")
        cells[1].metric("From counting", f"± {life.counting_sd:.2f} s")
        cells[2].metric("From the monitor values", f"± {life.monitor_sd:.2f} s")
        cells[3].metric(
            "Probability of this χ²",
            f"{F.p_value(life.line.chi2, life.line.dof):.2f}" if life.line.dof else "no freedom")
    if used:
        p.draw("lifetime_fit")
    for r in s.results(m):
        if r.problem:
            st.warning(f"Series {r.series}: {r.problem}.")
    st.caption(
        "The proton detection efficiency is taken as one. Backscattering, the beam halo and the "
        "absorption of neutrons are not in this number. Add them below."
    )
    if life is not None:
        st.subheader("Systematic corrections")
        st.markdown("Type the correction in seconds and its uncertainty. The uncertainties are "
                    "added in quadrature.")
        if "corrections" not in s.store():
            s.put("corrections", pd.DataFrame(
                {"use": True, "effect": EFFECTS, "seconds": 0.0, "sd": 0.0}))
        if "corrections_editor" not in st.session_state:
            st.session_state["corrections_base"] = s.get("corrections").copy()
        a, b = st.columns([1.7, 1], gap="large")
        with a:
            edited = st.data_editor(
                st.session_state["corrections_base"], key="corrections_editor", hide_index=True,
                width="stretch", num_rows="dynamic",
                column_config={
                    "use": st.column_config.CheckboxColumn("Use", default=True),
                    "effect": st.column_config.TextColumn("Effect", width="medium"),
                    "seconds": st.column_config.NumberColumn("Correction (s)", format="%.2f",
                                                             default=0.0),
                    "sd": st.column_config.NumberColumn("Uncertainty (s)", min_value=0.0,
                                                        format="%.2f", default=0.0)})
            s.put("corrections", edited)
        seconds, counting, systematic = s.corrected(life)
        with b:
            st.metric("Corrected lifetime",
                      f"{seconds:.1f} ± {np.hypot(counting, systematic):.1f} s")
            st.metric("Statistical", f"± {counting:.2f} s")
            st.metric("Systematic", f"± {systematic:.2f} s")
        if s.get("nonlinearity") and any(
                "nonlinearity" in str(e).lower() and v
                for e, v in zip(edited["effect"], edited["seconds"], strict=True)):
            st.warning("The nonlinearity factor is on for each trap length, and the table has a "
                       "correction for it too. Use only one of them.")
with tab_methods:
    table = s.lifetime_table()
    if table["lifetime"].isna().all():
        st.info("The fit needs at least two different trap lengths.")
    else:
        p.draw("lifetime_by_method")
        shown = table.copy()
        shown["method"] = shown["method"].map(METHOD_NAMES)
        shown["counting"] = shown["counting"].map(s.COUNTING)
        for key in ("slope", "slope_sd", "intercept"):
            shown[key] *= 1e4
        st.dataframe(
            shown, hide_index=True, width="stretch",
            column_config={
                "method": "Method", "counting": "Counting",
                "lifetime": st.column_config.NumberColumn("Lifetime (s)", format="%.2f"),
                "lifetime_sd": st.column_config.NumberColumn("±", format="%.2f"),
                "slope": st.column_config.NumberColumn("Slope (10⁻⁴/cm)", format="%.5f"),
                "slope_sd": st.column_config.NumberColumn("± ", format="%.5f"),
                "intercept": st.column_config.NumberColumn("Intercept (10⁻⁴)", format="%.4f"),
                "chi2": st.column_config.NumberColumn("χ²", format="%.2f"),
                "dof": "Degrees of freedom", "series": "Series",
            },
        )
with tab_test:
    st.markdown(
        "Use this tab to see if the result moves with a trap setting, such as the mirror voltage, "
        "the ramp or the trapping time. The values come from the table on the Series and trap "
        "page."
    )
    a, b = st.columns(2)
    sources = {"setting": "Tested setting", "trap_ms": "Trapping time"}
    with a:
        source = s.control(st.radio, "Horizontal axis", "test:x", "setting", options=sources,
                           format_func=sources.get, horizontal=True)
    with b:
        s.control(st.text_input, "Name of the setting", "test:name",
                          "Mirror voltage (V)", disabled=source != "setting")
    rows = [r for r in s.results(m) if np.isfinite(getattr(r, source))]
    groups: dict[float, set] = {}
    for r in rows:
        groups.setdefault(getattr(r, source), set()).add(r.length)
    choices = {"ratio": "Rate ratio of each series"}
    if any(len(v) > 1 for v in groups.values()):
        choices["lifetime"] = "Lifetime at each value"
    what = s.control(st.radio, "Vertical axis", "test:y", "ratio", options=choices,
                     format_func=choices.get, horizontal=True)
    points = p.test_points()
    if points.empty:
        st.info("Type the values of the setting on the Series and trap page first."
                if source == "setting" else "The trapping times are missing.")
    else:
        if what == "ratio" and len({r.length for r in rows}) > 1:
            st.warning("These series have different trap lengths, so the ratio changes with the "
                       "length too.")
        low, high = float(points["x"].min()), float(points["x"].max())
        s.put("test:span", None)
        if high > low:
            s.put("test:span", st.slider("Range of the line fit", low, high, (low, high),
                                         key=f"span:{source}:{low:g}:{high:g}"))
        p.draw("systematic_test")
