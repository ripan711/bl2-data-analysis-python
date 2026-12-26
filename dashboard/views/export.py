import io
import zipfile

import low_memory
import panels
import plots as p
import state as s
import streamlit as st

from bl2proton.settings import METHOD_NAMES
from bl2proton.tables import WRITERS

st.title("Save results")
panels.need_data()
panels.need_gates()

st.subheader("Plots and tables")
if s.has_protons():
    how = p.low_first(s.COUNTING[s.counting()])
    st.markdown(
        f"The plots use **{METHOD_NAMES[s.method()]}**, **{how}** and "
        f"**{s.series_name(s.active_series())}**, as chosen on the left. Changes from the Plot "
        "editor are included when they are switched on there."
    )
kinds = {"png": "PNG", "svg": "SVG", "pdf": "PDF"}
ready = {k: v for k, v in p.PLOTS.items() if v.ready() and v.export}
a, b, c = st.columns([1, 1, 2])
with a:
    kind = s.control(st.radio, "Image format", "export:kind", "png", options=kinds,
                     format_func=kinds.get, horizontal=True)
with b:
    sizes = [150, 300] if s.online() else [150, 300, 600]
    dpi = s.control(st.selectbox, "Dots per inch of PNG images", "export:dpi", sizes[-2],
                    options=sizes, disabled=kind != "png")
with c:
    left_out = st.multiselect("Leave out", list(ready), key="export_skip",
                              format_func=lambda k: ready[k].title,
                              placeholder="Choose plots that you do not need")


def tables() -> dict[str, bytes | str]:
    out = {"settings.yaml": s.data().settings.to_yaml()}
    numbers = [int(v) for v in s.series_info()["series"]]
    for key in p.table_names():
        if key in p.WHOLE_TABLES:
            out[f"{key}.csv"] = p.table(key, numbers).to_csv(index=False)
        elif key != "events":
            for number in numbers:  # each series has its own tables
                out[f"{key}_{number}.csv"] = p.table(key, [number]).to_csv(index=False)
    out["selection.txt"] = selection()
    if s.has_protons():
        m, series = s.method(), s.active_series()
        out[f"bands_{series}_{m}.csv"] = s.count(m, series).bands.to_csv(index=False)
    return out


def selection() -> str:
    """The choices behind the numbers, in words."""
    d = s.data()
    lines = [f"Data folder: {d.folder}", f"Proton files: _{d.stream}",
             f"Neutron files: _{d.neutron_type}",
             f"Runs switched off: {sorted(s.runs_off()) or 'none'}",
             f"Trap: {s.trap()}", f"Trap length: {s.LENGTHS[s.get('length_source', 'table')]}",
             f"Nonlinearity factor: {'on' if s.get('nonlinearity') else 'off'}", ""]
    if not s.has_protons():
        return "\n".join(lines)
    series = s.active_series()
    lines += [f"Method: {METHOD_NAMES[s.method()]}", f"Counting: {s.COUNTING[s.counting()]}", ""]
    for k in s.methods():
        g = s.gates(k, series)
        lines += [
            METHOD_NAMES[k],
            f"  Signal window (samples): {g.signal[0]:g} to {g.signal[1]:g}",
            f"  Background window (samples): {g.background[0]:g} to {g.background[1]:g}",
            f"  Both end samples count: {'yes' if g.include_stop else 'no'}",
            f"  Energy cut: {s.CUTS[s.get(f'cut:{k}', 'off')]}"
            + (f", {g.cut[0]:.1f} to {g.cut[1]:.1f} a.u." if g.cut else ""),
            f"  Proton bands of series {series} (a.u.): "
            + ", ".join(f"{a:.1f} to {b:.1f}" for a, b in g.bands),
            f"  keV for one count: {s.factor(k):.8f}",
        ]
    return "\n".join(lines) + "\n"


if st.button("Prepare the plots and tables", type="primary", key="prepare"):
    makers = [k for k in ready if k not in left_out]
    bar = st.progress(0.0)
    memory = io.BytesIO()
    problems = []
    with zipfile.ZipFile(memory, "w", zipfile.ZIP_DEFLATED) as archive:
        for i, name in enumerate(makers):
            bar.progress(i / len(makers), text=ready[name].title)
            try:
                figure = p.make(name, sized=True)
                if figure is None:
                    continue
                archive.writestr(f"plots/{name}.{kind}",
                                 low_memory.picture(figure, kind, dpi, p.changes(name).get("size")))
            except Exception as error:  # noqa: BLE001
                problems.append(f"{ready[name].title}: {error}")
        for name, text in tables().items():
            archive.writestr(f"tables/{name}", text)
    bar.empty()
    for problem in problems:
        st.warning(problem)
    st.session_state["archive"] = (memory.getvalue(), s.active_series())
if "archive" in st.session_state:
    content, series = st.session_state["archive"]
    st.download_button(f"Download the plots and tables, series {series}", content,
                       f"bl2_series_{series}.zip", "application/zip", icon=":material/download:")

if s.online():
    st.caption("On your own computer this page also saves the whole analysis in a folder.")
    st.stop()

st.subheader("Save the whole analysis")
st.markdown(
    "This keeps every event with all its columns, the runs, the neutron counts, the series "
    "summary and the settings in a folder. The program opens the folder again without the "
    "waveform files."
)
if st.session_state.get("saved_to"):
    st.caption(f"Last saved in {st.session_state['saved_to']}")
a, b = st.columns([1.6, 1])
with a:
    s.control(st.text_input, "Folder", "save_folder", s.default_save_folder())
with b:
    s.control(st.multiselect, "Tables with every event", "save_formats", ["csv"],
              options=list(WRITERS), format_func=lambda k: WRITERS[k][0], to=list,
              disabled=not s.has_protons())
if st.button("Save the analysis", key="save_analysis"):
    try:
        with st.spinner("Saving"):
            where = s.save_everything(s.get("save_folder"), s.get("save_formats"))
    except OSError as error:
        st.error(str(error))
    else:
        st.session_state["saved_to"] = where
        st.success(f"Saved in {where}")

st.subheader("My choices for other series")
st.markdown(
    "The windows, cuts, proton bands, scales, trap, monitor values and plot changes go into one "
    "small file. Open it later to use the same choices for other series. A saved analysis has "
    "them too."
)
a, b = st.columns([1, 1.6], gap="large")
a.download_button("Save my choices", s.choices(whole=False), "bl2_choices.json",
                  "application/json", icon=":material/download:")
with b:
    sent = st.file_uploader("Open a file with choices", type=["json"], key="choices_file")
    if sent is not None and st.button("Use these choices", key="use_choices"):
        try:
            s.use_choices(sent.getvalue().decode("utf-8"))
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            st.error(f"This is not a file with choices. {error}")
        else:
            st.rerun()
