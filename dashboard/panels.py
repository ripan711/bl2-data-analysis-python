"""Input panels that more than one page shows."""

from __future__ import annotations

import plots as p
import state as s
import streamlit as st

from bl2proton.counting import presets
from bl2proton.figures import COLOR_MAPS
from bl2proton.settings import METHOD_NAMES, SAMPLES
from bl2proton.units import BIN, KEV, MICRO, SAMPLE

CUSTOM = "My own windows"


def need_data() -> None:
    """Stop the page when nothing is loaded yet."""
    if s.data() is None:
        st.info("No data yet. Open the synthetic data or read your own files first.")
        example_button("need_example")
        st.stop()


def need_protons() -> None:
    need_data()
    if not s.has_protons():
        st.info("Only neutron files are loaded. This page needs proton files too.")
        st.page_link("views/files.py", label="Read proton files", icon=":material/folder_open:")
        st.stop()


def need_neutrons() -> None:
    need_data()
    if not s.has_neutrons():
        st.info("Only proton files are loaded. This page needs the neutron files too.")
        st.page_link("views/files.py", label="Read neutron files", icon=":material/folder_open:")
        st.stop()


def example_button(key: str, own_files: bool = True) -> None:
    """Buttons that open the synthetic data. The first time they have to be fetched or made."""
    ready = s.has_example()
    kind = "primary" if own_files else "secondary"
    make = False
    if ready:
        a, b, _ = st.columns([1.2, 1, 2.6])
        get = a.button("Open the example data", type=kind, key=key)
    else:
        a, c, b = st.columns([1.3, 1.3, 1.8])
        get = a.button("Download the synthetic data", type=kind, key=key,
                       icon=":material/download:")
        make = c.button("Make the synthetic data", key=f"{key}_make", icon=":material/build:")
    if own_files:
        b.page_link("views/files.py", label="Read my own files", icon=":material/folder_open:")
    st.caption(
        "The example is a synthetic measurement with seven trap lengths and 100 runs for each. "
        "Waveform files of the first runs come with it, in the same layout as the experiment."
        + ("" if ready else
           "  \nBoth buttons give the same data and are needed only once. The download has 61 MB. "
           "Making them on this computer takes a few minutes and up to 2 GB of free space, of "
           "which 110 MB stay used. They go into the folder example_data.")
    )
    if get or make:
        if not ready:
            fetch(make)
        with st.spinner("Opening the example data"):
            s.open_example()
        if not own_files:
            s.put("read_message", "Opened the example data.")
        st.rerun()


def fetch(make: bool = False) -> None:
    """Download or make the synthetic data and show how far it is."""
    words = "Making the synthetic data" if make else "Downloading the synthetic data"
    bar = st.progress(0.0, words)
    try:
        (s.make_example if make else s.get_example)(
            lambda share, text: bar.progress(share, f"{words}, {100 * share:.0f} %. {text}"))
    except (OSError, RuntimeError, ValueError) as error:
        bar.empty()
        st.error("The synthetic data could not be made. The last lines were:" if make else
                 "The download did not work. Please try again"
                 + ("." if s.online() else ", or press **Make the synthetic data**."))
        st.code(str(error))
        st.stop()
    bar.empty()


def open_online() -> None:
    """The online version opens the synthetic data by itself."""
    if not s.has_example():
        st.info("The program is waking up and gets its data. This is needed only once.")
        fetch()
    with st.spinner("Opening the synthetic data"):
        s.open_example()
    st.rerun()


def need_gates() -> None:
    """Stop with a plain message when the windows or bands make no sense."""
    m = s.method()
    try:
        for m in s.methods():
            for number in s.series_info()["series"]:
                s.gates(m, int(number))
    except ValueError as error:
        st.error(f"{METHOD_NAMES[m]}: {error} Correct it under Windows, cut and proton bands.")
        st.stop()
    if s.methods() and not s.scale_is_known(s.method()) and s.get("energy_unit", KEV) == KEV:
        st.warning(
            "Only the trapezoid filter was used, so there is no spec amp peak to set its keV "
            "scale. The energies below use the scale of the spec amp. Add another method, or type "
            "the scale on the Energy calibration page."
        )


def color_choice() -> None:
    s.control(st.selectbox, "Colors of the maps", "color_map", next(iter(COLOR_MAPS)),
              options=list(COLOR_MAPS))


MAP_STYLES = {"sides": "With both spectra", "alone": "Map alone"}


def map_style() -> None:
    s.control(st.radio, "Style of the map", "map_style", "sides", options=MAP_STYLES,
              format_func=MAP_STYLES.get, horizontal=True)


def pick_view(name: str, views: dict[str, str]) -> str:
    """A row of buttons. Only the chosen view is drawn, which keeps a page quick."""
    return s.control(st.radio, "View", f"view:{name}", next(iter(views)), options=views,
                     format_func=views.get, horizontal=True, label_visibility="collapsed")


def warn_every_opening() -> None:
    """The _5 files need an energy cut before their timing spectrum means anything."""
    m = s.method()
    if s.needs_cut(m) and s.counting() == "poisson":
        st.warning(
            "The _5 files hold every trap opening, also the empty ones. Apply the energy cut to "
            "both counts, or the timing spectrum counts noise as protons."
        )


def _window_input(label: str, m: str, part: int, end: int) -> None:
    unit = s.time_unit()
    now = s.windows(m)
    key = f"w:window:{m}:{part}:{end}:{unit.kind}"
    st.session_state[key] = float(unit.show(now[part][end]))

    def changed():
        new = [list(w) for w in s.windows(m)]
        new[part][end] = unit.sample(st.session_state[key])
        s.put(f"windows:{m}", tuple(tuple(w) for w in new))

    st.number_input(
        f"{label} ({unit.short})", key=key, on_change=changed, step=unit.step * 10,
        format={MICRO: "%.1f", BIN: "%.0f", SAMPLE: "%.0f"}[unit.kind],
        min_value=float(unit.show(0)), max_value=float(unit.show(SAMPLES)),
    )


def windows_panel(expanded: bool = False) -> None:
    """Time windows, energy cut and proton bands of the method in use."""
    m = s.method()
    unit = s.energy_unit()
    name = "Windows, cut and proton bands: " + METHOD_NAMES[m]
    with st.expander(name, expanded=expanded, icon=":material/crop:"):
        a, b, c = st.columns(3, gap="large")
        with a:
            st.markdown("**Time windows**")
            choices = presets(m)
            key = f"w:preset:{m}"
            now = s.windows(m)
            st.session_state[key] = next((k for k, v in choices.items() if v == now), CUSTOM)

            def pick():
                chosen = st.session_state[key]
                if chosen in choices:
                    s.put(f"windows:{m}", choices[chosen])

            st.selectbox("Preset", [*choices, CUSTOM], key=key, on_change=pick)
            x, y = st.columns(2)
            with x:
                _window_input("Signal from", m, 0, 0)
                _window_input("Background from", m, 1, 0)
            with y:
                _window_input("to", m, 0, 1)
                _window_input("to ", m, 1, 1)
            s.control(st.checkbox, "Count both end samples, as in the standard analysis",
                      "include_stop", True,
                      help="On means from ≤ t ≤ to, and the sample between two windows that touch "
                           "is in both. Off means from ≤ t < to.")
        with b:
            st.markdown("**Energy cut**")
            s.control(st.radio, "Apply the cut to", f"cut:{m}", "off", options=s.CUTS,
                      format_func=s.CUTS.get)
            if s.get(f"cut:{m}") != "off":
                x, y = st.columns(2)
                shape = "%.1f" if unit.kind == KEV else "%.0f"
                for place, end, default in ((x, "low", 1000.0), (y, "high", 60000.0)):
                    with place:
                        s.control(st.number_input, f"{end.capitalize()} ({unit.short})",
                                  f"cut:{m}:{end}", default, to=lambda v: float(unit.show(v)),
                                  back=unit.counts, tag=unit.kind, format=shape)
        with c:
            st.markdown("**Proton bands**")
            s.control(st.radio, "Place the band edges with", f"bands:{m}", "series",
                      options=s.BANDS, format_func=s.BANDS.get)
            if s.get(f"bands:{m}") == "fixed":
                _band_edges(m, unit)
            elif s.get(f"bands:{m}") == "width":
                st.caption("Singles lie within four widths w of the peak. The next bands follow "
                           "without a gap and are symmetric about 2, 3 and 4 times the peak.")
            else:
                x, y = st.columns(2)
                with x:
                    s.control(st.number_input, "Lowest edge / peak", "bands:lowest", 0.30,
                              min_value=0.05, max_value=0.95, step=0.05, format="%.2f")
                with y:
                    s.control(st.number_input, "Number of bands", "bands:number", 4,
                              min_value=1, max_value=6, step=1)
                st.caption("The other edges sit at 1.5, 2.5, 3.5 … times the single-proton peak.")


def _band_edges(m: str, unit) -> None:
    name = f"bands:{m}:edges"
    if not s.get(name):
        s.put(name, list(s.KEV_EDGES))
    k = s.factor(m)  # the edges are kept in keV
    key = f"w:{name}:{unit.kind}"
    digits = 2 if unit.kind == KEV else 0
    st.session_state[key] = ", ".join(f"{unit.show(v / k):.{digits}f}" for v in s.get(name))

    def changed():
        text = st.session_state[key].replace(";", ",").replace(" ", ",")
        try:
            values = [k * unit.counts(float(v)) for v in text.split(",") if v]
        except ValueError:
            s.put("band_error", "Write the edges as numbers with commas between them.")
            return
        if len(values) < 2 or any(b <= a for a, b in zip(values, values[1:], strict=False)):
            s.put("band_error", "Give at least two edges in rising order.")
            return
        s.put("band_error", "")
        s.put(name, values)

    st.text_input(f"Edges ({unit.short})", key=key, on_change=changed)
    if s.get("band_error"):
        st.error(s.get("band_error"))
    st.button("Use 10, 30, 50, 70 and 90 keV", key=f"edges:{m}",
              on_click=lambda: s.put(name, list(s.KEV_EDGES)))


def axes_panel(near: bool = True, wide: bool = True, time: bool = True) -> None:
    """Bin widths and axis ends."""
    unit = s.energy_unit()
    defaults = p.bin_defaults()
    kev = unit.kind == KEV
    with st.popover("Bins and axes", icon=":material/settings:"):
        s.control(st.toggle, "Logarithmic counts", "log_counts", True)
        s.control(st.number_input, f"Energy bin ({unit.short})", f"bin:{unit.kind}:width",
                  defaults["width"], min_value=0.05 if kev else 10.0,
                  max_value=10.0 if kev else 3000.0, step=0.1 if kev else 20.0,
                  format="%.2f" if kev else "%.0f")
        if wide:
            s.control(st.number_input, f"End of the full energy axis ({unit.short})",
                      f"bin:{unit.kind}:wide", defaults["wide"],
                      min_value=20.0 if kev else 5000.0, step=10.0 if kev else 2000.0,
                      format="%.0f")
        if near:
            s.control(st.number_input, f"End of the counting axis ({unit.short})",
                      f"bin:{unit.kind}:near", defaults["near"],
                      min_value=20.0 if kev else 5000.0, step=10.0 if kev else 2000.0,
                      format="%.0f")
        if time:
            s.control(st.number_input, "Time bin (samples)", "time_bin", 4, min_value=1,
                      max_value=64, step=1)
        color_choice()
        choices = {"near": "Counting axis", "wide": "Full energy axis"}
        s.control(st.radio, "Energy range of the map", "map_range", "near", options=choices,
                  format_func=choices.get, horizontal=True)
