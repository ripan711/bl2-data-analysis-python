import numpy as np
import pandas as pd
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton import figures as F
from bl2proton import tables
from bl2proton.io import open_waveforms
from bl2proton.process import with_waveforms
from bl2proton.settings import GAUSS, METHOD_NAMES, SPEC, TRAP


def in_words(value) -> str:
    """A number as text, with enough digits to work with."""
    if isinstance(value, bool | np.bool_):
        return "yes" if value else "no"
    if isinstance(value, str):
        return value
    if not np.isfinite(value):
        return "none"
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:.6g}"


st.title("Waveforms")
panels.need_protons()
panels.need_gates()
view = panels.pick_view("waveforms", {"one": "One event", "pile": "Many events together",
                                      "shape": "Pulse shape"})
if view == "shape":
    p.draw("pulse_shape", "The pulse width is not in this saved analysis.")
    st.caption("Protons make pulses of one width. Points far from the band are noise, sparks or "
               "two protons that arrived at different times.")
    st.stop()

m, series = s.method(), s.active_series()
marks = s.count(m, series).marks
all_runs = s.used_runs(series)
here = with_waveforms(all_runs)
marks = marks[marks["run"].isin(here["run"])]
if marks.empty:
    st.info("The waveform files of this series are not on this computer." if len(all_runs)
            else "All runs of this series are switched off.")
    st.stop()
if len(here) < len(all_runs):
    st.caption(f"Waveform files are on this computer for {len(here)} of the {len(all_runs)} runs.")
if view == "pile":
    kinds = {"1": "1 proton, signal window", "2": "2 protons, signal window",
             "background": "Background window", "all": "Every event"}
    a, b = st.columns([2, 1])
    with a:
        s.control(st.radio, "Events", "pile_kind", "1", options=kinds, format_func=kinds.get,
                  horizontal=True)
    with b:
        panels.color_choice()
    p.draw("spec_amp_pile", "There is no such event in the waveform files.")
    p.draw("preamp_pile", "There is no such event in the waveform files.")
    st.caption("Each waveform is moved to a baseline of zero. The line is the average of all "
               "waveforms in the plot.")
    st.stop()
KINDS = {
    "all": "Every event",
    "1": "1 proton, signal window",
    "2": "2 protons, signal window",
    "3": "3 or more protons, signal window",
    "background": "Background window",
    "outside": "Signal window, outside the bands",
    "rail": "Over the digitizer range",
    "missing": "Not found by this method",
}
rows = s.data().events.loc[marks.index]
masks = {
    "all": np.ones(len(marks), bool),
    "1": (marks["signal"] & (marks["band"] == 1)).to_numpy(),
    "2": (marks["signal"] & (marks["band"] == 2)).to_numpy(),
    "3": (marks["signal"] & (marks["band"] >= 3)).to_numpy(),
    "background": marks["background"].to_numpy(),
    "outside": (marks["signal"] & (marks["band"] == 0)).to_numpy(),
    "rail": (rows["preamp_rail"] if m == TRAP else rows["spec_rail"]).to_numpy(),
    "missing": (~marks["found"]).to_numpy(),
}
if m == TRAP:
    masks["missing"] |= ~rows["trap_complete"].to_numpy(bool)
a, b, c, d = st.columns([2.2, 1.2, 0.6, 0.6], vertical_alignment="bottom")
with a:
    kind = s.control(st.selectbox, "Show", "event_kind", "all", options=KINDS,
                     format_func=lambda k: f"{KINDS[k]} ({int(masks[k].sum()):,})")
chosen = rows[masks[kind]]
if chosen.empty:
    st.info("This series has no such event. Choose another kind.")
    st.stop()
last = len(chosen)


def move(step: int) -> None:
    s.put("event_number", int(np.clip(s.get("event_number", 1) + step, 1, last)))


if s.get("event_number", 1) > last:
    s.put("event_number", 1)
with b:
    number = s.control(st.number_input, f"Event, 1 to {last:,}", "event_number", 1, min_value=1,
                       max_value=last, step=1)
c.button("Previous", on_click=move, args=(-1,), width="stretch", disabled=number <= 1)
d.button("Next", on_click=move, args=(1,), width="stretch", disabled=number >= last)

event = chosen.iloc[int(number) - 1]
runs = s.data().runs
path = runs.loc[(runs["series"] == series) & (runs["run"] == event["run"]), "path"].iloc[0]
try:
    record = open_waveforms(path, [int(event["row"])], patient=False)[0]
except (OSError, ValueError) as error:
    st.error(f"The waveform file cannot be read any more. {error}")
    st.stop()
spec, preamp = np.array(record["spec"], float), np.array(record["preamp"], float)
used = s.settings()
found = F.quick_event(spec, preamp, used)
name = f"Series {series}, run {int(event['run'])}, record {int(event['row'])}"
time = s.time_unit()
first = F.spec_waveform(spec, found, m, used, time, s.energy_unit(SPEC), name)
second = F.preamp_waveform(preamp, found, m, used, time, s.energy_unit(TRAP), name)
figures = [(second, "preamp"), (first, "spec_amp")] if m == TRAP else [
    (first, "spec_amp"), (second, "preamp")]
for column, (figure, key) in zip(st.columns(2, gap="medium"), figures, strict=True):
    with column:
        p.show(figure, f"wave_{key}", f"{key}_waveform")

st.subheader("The three methods for this event")
table = []
for k in (SPEC, GAUSS, TRAP):
    unit = s.energy_unit(k)
    energy, when = found[f"{k}_energy"], found[f"{k}_time"]
    ok = np.isfinite(energy)
    table.append(
        {
            "Method": METHOD_NAMES[k] + (" (in use)" if k == m else ""),
            f"Energy ({unit.short})": round(unit.show(energy), 3) if ok else None,
            "Pulse height (a.u.)": round(energy, 1) if ok else None,
            f"Time ({time.short})": round(time.show(when), 3) if ok else None,
            "Baseline (a.u.)": round(found[f"{k}_baseline"], 1) if ok else None,
        }
    )
st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
one = pd.DataFrame({k: [v] for k, v in found.items() if np.ndim(v) == 0} | {
    k: [event[k]] for k in ("series", "run", "row", "stamp", "preamp_stamp", "spec_rail",
                            "preamp_rail") if k in event})
every = tables.event_table(
    one, runs, used, {(k, series): s.gates(k, series) for k in s.methods()},
    {k: s.factor(k) for k in (SPEC, GAUSS, TRAP)}).iloc[0]
st.markdown("**Every value of this event**")
for tab, k in zip(st.tabs([*METHOD_NAMES.values(), "Record"]), [*METHOD_NAMES, ""], strict=True):
    with tab:
        names = [c for c in every.index if (c.split("_")[0] == k if k else
                                            c.split("_")[0] not in METHOD_NAMES)
                 or (k == "" and c.endswith("_rail"))]
        names = [c for c in names if k == "" or not c.endswith("_rail")]
        st.dataframe(pd.DataFrame({
            "Name": names, "Value": [in_words(every[c]) for c in names],
            "Unit": [tables.EVENT_COLUMNS[c][0].replace("us", "µs") for c in names],
            "Meaning": [tables.EVENT_COLUMNS[c][1] for c in names],
        }), hide_index=True, width="stretch", height=min(38 + 35 * len(names), 420))
st.page_link("views/extraction.py", label="Change the extraction settings and look again",
             icon=":material/tune:")
st.caption(
    "The trapezoid time is the start of the preamp step. The shaped spec amp pulse reaches its "
    "maximum about 14 µs later, so the time windows of the methods differ by the same amount."
)
