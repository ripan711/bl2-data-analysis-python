import panels
import plots as p
import streamlit as st

st.title("Stability checks")
panels.need_protons()
panels.windows_panel()
panels.need_gates()
panels.warn_every_opening()
st.markdown(
    "The proton count should not depend on small changes of the windows or the energy cut, and "
    "nothing should drift from run to run. These plots repeat the analysis many times with one "
    "value changed."
)
view = panels.pick_view("stability", {
    "end": "Window end", "start": "Window start", "cut": "Lowest energy",
    "runs": "Run by run", "ratio": "Rate ratio of each run", "left": "One series left out"})
if view in p.SCANS:
    p.draw({"end": "scan_window_end", "start": "scan_window_start",
            "cut": "scan_energy_cut"}[view], "There are no events to count in this series.")
    st.caption({
        "end": "The background window moves later when the signal window grows into it. A flat "
               "curve after the last protons means that the background is subtracted correctly.",
        "start": "A flat curve before the first protons means that nothing is lost at the start "
                 "of the window.",
        "cut": "The count falls where the cut starts to remove protons. A cut on the flat part "
               "removes only noise.",
    }[view] + " Neighboring points share almost all events, so they move together.")
elif view == "runs":
    p.draw("run_trends")
elif view == "ratio":
    p.draw("ratio_by_run", "This plot needs the neutron files and the trapping time.")
else:
    p.draw("one_series_left_out", "This check needs a lifetime fit with at least three series.")
    table = p.leave_out_table()
    if len(table):
        st.dataframe(table.round(3), hide_index=True, width="stretch")
