import panels
import plots as p
import state as s
import streamlit as st

from bl2proton import tables as T
from bl2proton.editor import RULES, keep_rows
from bl2proton.settings import METHOD_NAMES

SHOWN = 3000  # rows on the screen
ONLINE_VALUES = 5_000_000  # largest table that the online version writes

st.title("Tables")
panels.need_data()
panels.need_gates()
st.markdown(
    "Everything that the program knows about each event, run and series. Download a table for a "
    "spreadsheet or another program. The Igor Pro text file loads every column as a wave, with "
    "its unit and meaning in the wave note."
)
kinds = p.table_names()
a, b = st.columns([2.4, 1])
with a:
    kind = s.control(st.radio, "Table", "table_kind", next(iter(kinds)), options=kinds,
                     format_func=kinds.get, horizontal=True)
numbers = [int(v) for v in s.series_info()["series"]]
scopes = {"one": f"Series {s.active_series()}", "all": "All series"}
with b:
    scope = s.control(st.selectbox, "Series", "table_series", "one", options=scopes,
                      format_func=scopes.get, disabled=kind in p.WHOLE_TABLES)
table = p.table(kind, [s.active_series()] if scope == "one" else numbers)
groups: dict[str, list[str]] = {"All columns": list(table)}
if kind == "events":
    groups |= {METHOD_NAMES[m]: T.columns_of(m, table) for m in s.methods()}
a, b = st.columns([1, 2.4])
with a:
    group = s.control(st.selectbox, "Columns", f"table_group:{kind}", "All columns",
                      options=groups)
with b:
    picked = st.multiselect("Only these columns", groups[group], [],
                            key=f"table_columns:{kind}:{group}",
                            placeholder="All of them. Choose some to make the table shorter.")
columns = picked or groups[group]
with st.expander("Keep only some rows", icon=":material/filter_alt:"):
    rules = []
    for i in range(3):
        x, y, z = st.columns([2, 1, 2])
        rules.append({
            "column": x.selectbox("Column", [None, *table], key=f"rule:{kind}:{i}:c",
                                  format_func=lambda c: c or "No condition",
                                  label_visibility="visible" if i == 0 else "collapsed"),
            "sign": y.selectbox("Rule", list(RULES), key=f"rule:{kind}:{i}:s",
                                label_visibility="visible" if i == 0 else "collapsed"),
            "value": z.text_input("Value", key=f"rule:{kind}:{i}:v",
                                  placeholder="for example signal or 20",
                                  label_visibility="visible" if i == 0 else "collapsed")})
    try:
        table = keep_rows(table, rules)
    except ValueError as error:
        st.error(str(error))
        st.stop()
table = table[columns]
st.caption(f"{len(table):,} rows and {len(columns)} columns."
           + (f" The screen shows the first {SHOWN:,} rows. The file holds all of them."
              if len(table) > SHOWN else ""))
st.dataframe(
    table.head(SHOWN), hide_index=True, width="stretch", height=430,
    column_config={
        c: st.column_config.Column(help=" ".join(
            w for w in (T.EVENT_COLUMNS[c][1], f"({T.EVENT_COLUMNS[c][0]})"
                        if T.EVENT_COLUMNS[c][0] else "") if w))
        for c in table if kind == "events" and c in T.EVENT_COLUMNS})

st.subheader("Download")
a, b, c = st.columns([1.5, 1.2, 1], vertical_alignment="bottom")
with a:
    how = s.control(st.radio, "File type", "table_format", "itx", options=T.WRITERS,
                    format_func=lambda k: f"{T.WRITERS[k][0]} (.{k})", horizontal=True)
name = kind if scope == "all" or kind in p.WHOLE_TABLES else (
    f"{kind}_{s.active_series()}")
with b:
    prefix = st.text_input("Start of each wave name", f"s{s.active_series()}_"
                           if scope == "one" and kind not in p.WHOLE_TABLES else "",
                           key=f"prefix:{kind}:{scope}:{s.active_series()}", disabled=how != "itx",
                           help="Igor waves of two series need different names.")
mark = (s.data().token, kind, scope, tuple(columns), how, prefix, repr(rules), len(table),
        s.active_series())


def make_file() -> bytes:
    write = T.WRITERS[how][1]
    if how == "itx":
        return write(table, prefix, T.EVENT_COLUMNS if kind == "events" else None)
    return write(table)


ready = st.session_state.get("table_file")
too_large = s.online() and table.size > ONLINE_VALUES
if c.button("Make the file", type="primary", key="make_table", disabled=table.empty or too_large,
            width="stretch"):
    with st.spinner("Writing the table"):
        st.session_state["table_file"] = ready = (mark, make_file())
if ready and ready[0] == mark:
    st.download_button(f"Download {name}.{how} ({len(ready[1]) / 1e6:.1f} MB)", ready[1],
                       f"{name}.{how}", T.WRITERS[how][2], icon=":material/download:")
if too_large:
    st.caption("This table is too large for the online version. Choose one series or fewer "
               "columns. The program on your own computer writes all of it.")
if how == "itx":
    st.caption("In Igor Pro: Data > Load Waves > Load Igor Text. Words such as signal and "
               "background become text waves.")
if st.button("Plot columns of this table", icon=":material/edit:", key="plot_table",
             type="tertiary"):
    s.put("editor:source", "own")
    st.switch_page("views/editor.py")
