import numpy as np
import pandas as pd
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton import figures as F
from bl2proton.calibration import (
    DEFAULT_CENTER_MV,
    fit_am241,
    gain_from_center,
    read_histogram,
)
from bl2proton.settings import GAUSS, METHOD_NAMES, METHODS, SPEC, TRAP

st.title("Energy calibration")
st.markdown(
    "The 59.54 keV line of Am-241 gives the gain of the spec amp channel in keV per volt. The "
    "digitizer range turns volts into digitizer counts."
)
example = s.EXAMPLE / "files" / "am241_example.csv"
sources = {"example": "Artificial example", "file": "My own histogram"}
a, b = st.columns([1, 2])
with a:
    source = s.control(st.radio, "Am-241 histogram", "am:source", "example", options=sources,
                       format_func=sources.get)
raw, name = None, ""
with b:
    if source == "file":
        sent = st.file_uploader(
            "Text file with one column of counts, or two columns with mV and counts",
            type=["csv", "txt", "dat"])
        x, y = st.columns(2)
        with x:
            first = s.control(st.number_input, "First bin (mV)", "am:first", 0.0)
        with y:
            step = s.control(st.number_input, "Bin width (mV)", "am:step", 1.0, min_value=0.001)
        if sent is not None:
            raw, name = sent.getvalue(), sent.name
    elif example.exists():
        raw, name, first, step = example.read_bytes(), "Artificial example", 0.0, 1.0
if raw is not None:
    try:
        mv, counts = read_histogram(raw, first, step)
    except ValueError as error:
        st.error(str(error))
    else:
        low, high = float(mv.min()), float(mv.max())
        guess = float(mv[int(np.argmax(np.convolve(counts, np.ones(5), mode="same")))])
        span = st.slider("Fit range (mV)", low, high,
                         (max(low, 0.93 * guess), min(high, 1.07 * guess)), key=f"am:{name}")
        found = None
        try:
            found = fit_am241(mv, counts, *span)
        except ValueError as error:
            st.warning(str(error))
        p.show(F.am241(mv, counts, found, name), "am241", "am241_calibration")
        if found is not None and st.button(
            f"Use {found.gain:.4f} keV/V for the energy axis", type="primary", key="use_gain"
        ):
            s.put("gain", found.gain)
            st.rerun()

st.subheader("Scale of each method")
s.put("gain", s.get("gain") or gain_from_center(DEFAULT_CENTER_MV))
s.control(st.number_input, "Gain (keV/V)", "gain", gain_from_center(DEFAULT_CENTER_MV),
          min_value=0.01, step=0.01, format="%.4f",
          help="59.54 keV divided by the Am-241 peak position in volts.")
modes = {
    "same": "Same scale as the spec amp",
    "match": "Match the single-proton peak to the spec amp",
    "manual": "Type the scale",
}
left, right = st.columns(2, gap="large")
for column, k, default in ((left, GAUSS, "same"), (right, TRAP, "match")):
    with column:
        s.control(st.radio, METHOD_NAMES[k], f"scale:{k}", default, options=modes,
                  format_func=modes.get)
        if s.get(f"scale:{k}") == "manual":
            s.control(st.number_input, "keV for one count (10⁻³)", f"scale:{k}:value",
                      s.factor(SPEC), to=lambda v: 1e3 * v, back=lambda v: 1e-3 * v,
                      min_value=0.0001, step=0.01, format="%.5f")
st.caption(
    "Am-241 is measured through the spec amp. The preamp channel has its own gain, so the "
    "trapezoid energies get their keV scale from the proton peak unless you type one."
)
rows = []
if s.has_protons():
    panels.need_gates()
for k in s.methods() or METHODS:
    peak = s.peak(k) if s.has_protons() else None
    rows.append(
        {
            "Method": METHOD_NAMES[k],
            "keV for one count (10⁻³)": round(1e3 * s.factor(k), 5),
            "Single-proton peak (a.u.)": round(peak.center, 1) if peak else None,
            "Single-proton peak (keV)": round(peak.center * s.factor(k), 3) if peak else None,
            "FWHM (keV)": round(peak.fwhm * s.factor(k), 3) if peak else None,
        }
    )
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
