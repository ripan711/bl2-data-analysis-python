from dataclasses import replace

import numpy as np
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton import figures as F
from bl2proton.process import with_waveforms
from bl2proton.scan import scan_energy_filter
from bl2proton.settings import SAMPLES, Settings

st.title("Extraction settings")
now = s.settings()
tab_edit, tab_scan, tab_file = st.tabs(
    ["Settings for the three methods", "Scan of the energy filter", "Settings file"]
)

with tab_edit:
    st.caption("Change the values, press the button, then extract again.")
    version = s.get("settings_version", 0)
    with st.form(f"settings:{version}"):
        a, b, c = st.columns(3, gap="large")
        with a:
            st.markdown("**Spec amp maximum**")
            x, y = st.columns(2)
            start = x.number_input("Search from sample", 0, SAMPLES - 1, now.spec.search_start)
            stop = y.number_input("to sample", 1, SAMPLES, now.spec.search_stop)
            exclusion = st.number_input(
                "Samples left out around the peak", 0, 1023, now.spec.exclusion,
                help="The average of the other samples is the baseline.")
            st.markdown("**Digitizer**")
            sample = st.number_input("Sample interval (µs)", 0.001, 10.0,
                                     now.digitizer.sample_us, format="%.3f")
            trigger = st.number_input("Trigger sample", 0, SAMPLES - 1,
                                      now.digitizer.trigger_sample)
            volts = st.number_input("Spec amp range (V)", 0.1, 40.0, now.digitizer.spec_range_v,
                                    help="Full range of the spec amp channel. It was 4 V in the "
                                         "older runs and 10 V in the newer ones.")
            openings = st.number_input(
                "Trap openings in one run", 1, 10_000_000, now.digitizer.openings_per_run,
                help="Used for proton files that are read without their neutron files.")
        with b:
            st.markdown("**Gaussian fit**")
            ranges = {"whole": "Whole waveform", "peak": "Around the peak"}
            fit_range = st.radio("Samples in the fit", list(ranges), format_func=ranges.get,
                                 index=list(ranges).index(now.gauss.fit_range))
            half = st.number_input("Samples on each side of the peak", 20, 1000,
                                   now.gauss.half_range, help="Only for a fit around the peak.")
            width = st.number_input("Starting width w (samples)", 5.0, 600.0,
                                    now.gauss.start_width)
            low = st.number_input("Smallest width (samples)", 1.0, 600.0, now.gauss.min_width)
            high = st.number_input("Largest width (samples)", 10.0, 2000.0, now.gauss.max_width)
        with c:
            st.markdown("**Trapezoid filter**")
            x, y = st.columns(2)
            b0 = x.number_input("Baseline from sample", 0, SAMPLES - 1, now.trap.baseline_start)
            b1 = y.number_input("to sample ", 1, SAMPLES, now.trap.baseline_stop)
            er = x.number_input("Energy rise (samples)", 2, 1000, now.trap.energy_rise)
            et = y.number_input("Energy top (samples)", 0, 1000, now.trap.energy_top)
            tr = x.number_input("Time rise (samples)", 2, 1000, now.trap.time_rise)
            tt = y.number_input("Time top (samples)", 0, 1000, now.trap.time_top)
            decay = st.number_input("Preamp decay (samples)", 10.0, 100_000.0, now.trap.decay)
            crossing = st.number_input("Crossing level (%)", 5.0, 95.0, 100 * now.trap.crossing)
            points = {"step": "Start of the preamp step", "maximum": "Maximum of the time filter"}
            reference = st.radio("Time of the proton", list(points), format_func=points.get,
                                 index=list(points).index(now.trap.time_reference))
        if st.form_submit_button("Use these settings", type="primary"):
            new = Settings(
                replace(now.digitizer, sample_us=sample, trigger_sample=int(trigger),
                        spec_range_v=volts, openings_per_run=int(openings)),
                replace(now.spec, search_start=int(start), search_stop=int(stop),
                        exclusion=int(exclusion)),
                replace(now.gauss, fit_range=fit_range, half_range=int(half), start_width=width,
                        min_width=low, max_width=high),
                replace(now.trap, baseline_start=int(b0), baseline_stop=int(b1),
                        energy_rise=int(er), energy_top=int(et), time_rise=int(tr),
                        time_top=int(tt), decay=decay, crossing=crossing / 100,
                        time_reference=reference),
            )
            try:
                s.set_settings(new)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
    if st.button("Back to the standard settings", key="standard"):
        s.set_settings(Settings())
        s.put("settings_version", version + 1)
        st.rerun()

with tab_scan:
    st.markdown(
        "Each cell repeats the energy filter with another rise time and flat top. A smaller "
        "width means a sharper single-proton peak. The ratio of double to single protons should "
        "stay flat, because the filter must not lose or merge protons."
    )
    panels.need_protons()
    a, b, c = st.columns(3)
    with a:
        rises = s.control(st.multiselect, "Rise times (samples)", "scan:rises",
                          [60, 100, 140, 180, 220], options=list(range(20, 401, 20)), to=list)
    with b:
        tops = s.control(st.multiselect, "Flat tops (samples)", "scan:tops",
                         [20, 50, 80, 110], options=list(range(0, 301, 10)), to=list)
    with c:
        limit = s.control(st.number_input, "Events to use", "scan:limit", 2000, min_value=200,
                          max_value=20000, step=200)
    if st.button("Run the scan", type="primary", key="scan", disabled=not (rises and tops)):
        series = s.active_series()
        bar = st.progress(0.0)
        runs = with_waveforms(s.used_runs(series))
        rows = s.data().events
        rows = rows[(rows["series"] == series) & rows["run"].isin(runs["run"])]
        try:
            table = scan_energy_filter(
                rows, runs, now.trap, sorted(rises), sorted(tops),
                s.plain_gates("trap"), int(limit),
                lambda i, n: bar.progress(i / n, text=f"{i} of {n} filters"))
        except ValueError as error:
            st.error(str(error))
        else:
            st.session_state["scan_result"] = (series, table)
            bar.empty()
    if "scan_result" in st.session_state:
        series, table = st.session_state["scan_result"]
        good = table[np.isfinite(table["fwhm"])]
        if good.empty:
            st.warning("No single-proton peak was found. Use more events.")
        else:
            best = good.loc[good["fwhm"].idxmin()]
            grid = table.pivot(index="top", columns="rise", values=["fwhm", "doubles"])
            shape = (list(grid["fwhm"].columns), list(grid.index))
            used = (now.trap.energy_rise, now.trap.energy_top)
            top = (int(best["rise"]), int(best["top"]))
            text = f"Series {series}, trapezoid filter, {int(table['events'].iloc[0]):,} events"
            left, right = st.columns(2, gap="medium")
            with left:
                p.show(F.scan_map(*shape, grid["fwhm"].to_numpy(), "FWHM (%)",
                                  "Width of the single-proton peak", text, used, top), "scan_width")
            with right:
                p.show(F.scan_map(*shape, grid["doubles"].to_numpy(), "Doubles / singles (%)",
                                  "Double to single protons", text, used, top), "scan_doubles")
            if st.button(f"Use rise {top[0]} and top {top[1]}", key="scan_use",
                         disabled=top == used):
                s.set_settings(now.with_part("trap", energy_rise=top[0], energy_top=top[1]))
                s.put("settings_version", s.get("settings_version", 0) + 1)
                st.rerun()

with tab_file:
    st.download_button("Save the settings", now.to_yaml(), "bl2_settings.yaml", "text/yaml",
                       icon=":material/download:")
    sent = st.file_uploader("Open a settings file", type=["yaml", "yml"])
    if sent is not None and st.button("Use this file", key="use_file"):
        try:
            s.set_settings(Settings.from_yaml(sent.getvalue().decode("utf-8")))
        except (ValueError, TypeError, AttributeError) as error:
            st.error(f"This is not a settings file for the program. {error}")
        else:
            s.put("settings_version", s.get("settings_version", 0) + 1)
            st.rerun()
    st.code(now.to_yaml(), language="yaml")
