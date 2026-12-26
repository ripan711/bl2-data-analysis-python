import numpy as np
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton import deep
from bl2proton.settings import METHOD_NAMES, SAMPLES

st.title("Deep count")
panels.need_protons()
panels.windows_panel()
panels.need_gates()
panels.warn_every_opening()
m, series = s.method(), s.active_series()
count, gates = s.count(m, series), s.gates(m, series)
st.markdown(
    "This page follows every record of the series and shows how far the count moves when a choice "
    "changes. Nothing here changes the lifetime."
)
difference, error = deep.two_counts(count)
table = p.variant_table()
how = s.counting()
cells = st.columns(4)
cells[0].metric("Records", f"{len(count.marks):,}")
cells[1].metric("Openings without a record", f"{count.total['openings'] - len(count.marks):,}")
cells[2].metric("Direct − Poisson corrected",
                f"{difference:,.1f} ± {error:,.1f}" if np.isfinite(difference) else "not available",
                help="Both counts use the same events, so this error is smaller than the errors "
                     "of the two counts.")
moves = 100 * table[f"{how}_change"].abs().max() / table[how].iloc[0] if len(table) > 1 else np.nan
cells[3].metric("Largest change below", f"{moves:.2f} %" if np.isfinite(moves) else "not available")

view = panels.pick_view("deep", {
    "places": "Every record", "changes": "One choice changed", "flags": "Second look",
    "methods": "Two methods", "outside": "Outside of the peak"})
if view == "places":
    p.draw("record_places", "This series has no records.")
    st.dataframe(p.audit_table(), hide_index=True, width="stretch", column_config={
        "place": st.column_config.TextColumn("Where the record is", width="large"),
        "records": st.column_config.NumberColumn("Records", format="localized"),
        "percent": st.column_config.NumberColumn("Share (%)", format="%.3f"),
        "average_kev": st.column_config.NumberColumn("Average energy (keV)", format="%.2f")})
    st.caption("Each record is in exactly one row, so the rows add up to all records.")
elif view == "changes":
    p.draw("count_changes", "There are no protons to count in this series.")
    shown = table.rename(columns={"change": "Changed choice"})
    st.dataframe(shown.round(1), hide_index=True, width="stretch", column_config={
        f"{key}{part}": st.column_config.NumberColumn(label + text, format="%.1f")
        for key, label in (("poisson", "Poisson"), ("direct", "Direct"))
        for part, text in (("", ""), ("_sd", " ±"), ("_change", ", change"),
                           ("_change_sd", ", change ±"))})
    st.caption("The two counts of one row share most of their events. The error of a change is the "
               "root of the difference of the two variances.")
elif view == "flags":
    st.markdown("These records of the signal window need a second look. The Waveforms page can "
                "show the ones over the digitizer range and the ones without a result.")
    p.draw("second_look", "There are no records in the signal window.")
    st.dataframe(p.flag_table(), hide_index=True, width="stretch", column_config={
        "question": st.column_config.TextColumn("Records", width="large"),
        "records": st.column_config.NumberColumn("Number", format="localized")})
    st.page_link("views/waveforms.py", label="Look at the waveforms", icon=":material/show_chart:")
elif view == "methods":
    others = [k for k in s.methods() if k != m]
    if not others:
        st.info("Only one method was used for these events. Add another one on the Read files "
                "page.")
    else:
        s.control(st.radio, f"Compare {METHOD_NAMES[m]} with", "other", others[0], options=others,
                  format_func=METHOD_NAMES.get, horizontal=True)
        p.draw("same_number", "There are no records in the signal window.")
        st.caption("0 means that the energy lies outside of all proton bands.")
else:
    unit = s.time_unit()
    now = s.early(m)
    a, b, c = st.columns([1, 1, 2], vertical_alignment="bottom")
    for column, end, label in ((a, 0, "Early window from"), (b, 1, "to")):
        key = f"w:early:{m}:{end}:{unit.kind}"
        st.session_state[key] = float(unit.show(now[end]))

        def changed(end=end, key=key):
            new = list(s.early(m))
            new[end] = unit.sample(st.session_state[key])
            if 0 <= new[0] < new[1] <= gates.signal[0]:
                s.put(f"early:{m}", tuple(new))

        with column:
            st.number_input(f"{label} ({unit.short})", key=key, on_change=changed,
                            step=unit.step * 10, min_value=float(unit.show(0)),
                            max_value=float(unit.show(min(SAMPLES, gates.signal[0]))))
    if c.button("Back to the standard early window", key="early_back"):
        s.put(f"early:{m}", None)
        st.rerun()
    p.draw("outside_pulses")
    st.dataframe(p.outside_table(), hide_index=True, width="stretch", column_config={
        "quantity": st.column_config.TextColumn("Quantity", width="large"),
        "records": st.column_config.NumberColumn("Records", format="localized"),
        "value": st.column_config.NumberColumn("Rate", format="%.5g"),
        "sd": st.column_config.NumberColumn("±", format="%.2g"), "unit": "Unit"})
    st.caption("Proton energies outside of the arrival peak come from neutrons that decay in "
               "flight, so these protons were never trapped. Pulses at the end of the digitizer "
               "range come from high-energy particles.")
