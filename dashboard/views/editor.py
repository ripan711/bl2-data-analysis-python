import copy

import low_memory
import numpy as np
import pandas as pd
import panels
import plotly.graph_objects as go
import plots as p
import state as s
import streamlit as st

from bl2proton import editor as E
from bl2proton import figures as F
from bl2proton import tables as T

SOURCES = {"program": "A plot of this program", "own": "My own plot from a table"}
SIGNS = list(E.RULES)
TYPE = {"image/png": "PNG", "image/svg+xml": "SVG", "application/pdf": "PDF"}

st.title("Plot editor")
panels.need_data()
panels.need_gates()
source = s.control(st.radio, "Plot", "editor:source", "program", options=SOURCES,
                   format_func=SOURCES.get, horizontal=True, label_visibility="collapsed")
ready = {k: v for k, v in p.PLOTS.items() if v.ready()}
if source == "program":
    a, b = st.columns([2, 1], vertical_alignment="bottom")
    with a:
        plot = s.control(st.selectbox, "Plot", "editor:plot", next(iter(ready)), options=ready,
                         format_func={k: f"{v.group}: {v.title}" for k, v in ready.items()}.get)
    target = p.recipe_name(plot)
else:
    plot, target = "my_plot", "own"
version = s.get(f"version:{target}", 0)
recipe = s.store().setdefault(f"recipe:{target}", {})


def renew() -> None:
    """Give all inputs new names, so they show the values of another recipe."""
    s.put(f"version:{target}", s.get(f"version:{target}", 0) + 1)


def set_recipe(new: dict) -> None:
    s.put(f"recipe:{target}", new)
    renew()


def knob(widget, label: str, place: dict, name: str, now, after=None, **kw):
    """An input that writes into a dictionary only when the person changes it."""
    key = f"ed:{target}:{version}:{id(place)}:{kw.pop('tag', '')}{name}"
    if widget is st.selectbox and now not in list(kw["options"]):
        now = list(kw["options"])[0]
    st.session_state[key] = now

    def changed():
        place[name] = st.session_state[key]
        if after:
            after()

    return widget(label, key=key, on_change=changed, **kw)


# --- My own plot ------------------------------------------------------------


def layer_panel(layer: dict, index: int, kinds: dict[str, str], first: bool) -> None:
    """Inputs for one set of points, histogram or map."""
    a, b = st.columns(2)
    with a:
        knob(st.selectbox, "Table", layer, "table", layer.get("table"), options=list(kinds),
             format_func=kinds.get)
        if layer.get("table") not in kinds:
            layer["table"] = next(iter(kinds))
    with b:
        knob(st.selectbox, "Kind of plot", layer, "kind", layer.get("kind"),
             options=E.KINDS if first else E.KINDS[:4])
    table = tables[layer["table"]]
    numbers = [c for c in table if pd.api.types.is_numeric_dtype(table[c])]
    if layer.get("x") not in numbers:
        wanted = {"events": f"{s.method()}_energy_kev", "runs": "run", "neutrons": "run",
                  "summary": "trap_length_cm", "series": "trap_length_cm",
                  "lifetime": "lifetime"}[layer["table"]]
        layer["x"] = wanted if wanted in numbers else numbers[0]
    flat = layer["kind"] == "Histogram"
    a, b = st.columns(2)
    with a:
        knob(st.selectbox, "Horizontal axis", layer, "x", layer["x"], options=numbers)
    with b:
        if not flat:
            if layer.get("y") not in numbers:
                wanted = {"events": f"{s.method()}_time_us", "runs": f"{s.method()}_poisson",
                          "neutrons": "ratio", "summary": "ratio_poisson",
                          "series": f"{s.method()}_poisson_ratio",
                          "lifetime": "lifetime"}[layer["table"]]
                layer["y"] = wanted if wanted in numbers else numbers[-1]
            knob(st.selectbox, "Vertical axis", layer, "y", layer["y"], options=numbers)
    if layer["kind"] in ("Points", "Line", "Points and line"):
        a, b = st.columns(2)
        with a:
            guess = f"{layer['y']}_sd"
            if "error" not in layer or layer.get("error_of") != layer["y"]:
                layer["error"] = guess if guess in numbers else None
                layer["error_of"] = layer["y"]
            knob(st.selectbox, "Error bars", layer, "error", layer["error"],
                 options=[None, *numbers], placeholder="None")
        with b:
            few = [c for c in table if c in ("series", "run", "detector") or c.endswith(
                ("_window", "_protons")) or c in ("method", "counting")]
            knob(st.selectbox, "One curve for each", layer, "group", layer.get("group"),
                 options=[None, *few], placeholder="No splitting")
    elif flat:
        few = [c for c in table if c in ("series", "detector") or c.endswith(
            ("_window", "_protons"))]
        knob(st.selectbox, "One histogram for each", layer, "group", layer.get("group"),
             options=[None, *few], placeholder="No splitting")
    if layer["kind"] in ("Histogram", "2-D histogram", "3-D surface"):
        most = 3000 if flat else 400
        a, b, c = st.columns(3)
        with a:
            start = 200 if flat else (60 if layer["kind"] == "3-D surface" else 200)
            layer["bins"] = min(int(layer.get("bins", start)), most)
            knob(st.number_input, "Bins", layer, "bins", layer["bins"], min_value=2,
                 max_value=most, step=10)
        for place, key, words in ((b, "low", "From"), (c, "high", "To")):
            with place:
                knob(st.number_input, words, layer, key, layer.get(key), format="%g",
                     placeholder="auto")
        if not flat:
            _, b, c = st.columns(3)
            for place, key, words in ((b, "y_low", "Vertical from"), (c, "y_high", "to")):
                with place:
                    knob(st.number_input, words, layer, key, layer.get(key), format="%g",
                         placeholder="auto")
    rules = layer.setdefault("rules", [])
    for i, rule in enumerate(rules):
        a, b, c, d = st.columns([2, 1, 1.4, 0.6], vertical_alignment="bottom")
        with a:
            knob(st.selectbox, "Only rows where", rule, "column", rule.get("column"),
                 options=list(table))
            if rule.get("column") not in table:
                rule["column"] = next(iter(table))
        with b:
            knob(st.selectbox, "Rule", rule, "sign", rule.get("sign", "="), options=SIGNS)
        with c:
            knob(st.text_input, "Value", rule, "value", str(rule.get("value", "")))
        d.button("✕", key=f"rule_off:{index}:{i}:{version}", on_click=lambda i=i: rules.pop(i),
                 help="Remove this condition")
    a, b = st.columns(2)
    a.button("Add a condition", key=f"rule_add:{index}", type="tertiary", icon=":material/add:",
             on_click=lambda: rules.append({"column": next(iter(table)), "sign": "=",
                                            "value": ""}))
    if not first:
        b.button("Remove this layer", key=f"layer_off:{index}", type="tertiary",
                 icon=":material/delete:", on_click=lambda: layers.pop(index))
    if layer["kind"] in ("Histogram", "Points", "Points and line"):
        a, b, c = st.columns(3)
        with a:
            knob(st.selectbox, "Curve fit", layer, "fit", layer.get("fit", "None"),
                 options=["None", "Line", "Gaussian"])
        if layer.get("fit", "None") != "None":
            with b:
                knob(st.number_input, "Fit from", layer, "fit_low", layer.get("fit_low"),
                     format="%g", placeholder="auto")
            with c:
                knob(st.number_input, "Fit to", layer, "fit_high", layer.get("fit_high"),
                     format="%g", placeholder="auto")
    knob(st.text_input, "Name in the legend", layer, "name", layer.get("name", ""))


def column_labels() -> dict[str, str]:
    out = {k: f"{meaning} ({unit})" if unit else meaning
           for k, (unit, meaning) in T.EVENT_COLUMNS.items()}
    for m, name in p.METHOD_NAMES.items():
        for c, words in {"energy": "energy (a.u.)", "energy_kev": "energy (keV)",
                         "energy_v": "pulse height (V)", "time": "arrival time (samples)",
                         "time_us": "arrival time (µs)"}.items():
            out[f"{m}_{c}"] = f"{name}, {words}" if m != "spec" else words[0].upper() + words[1:]
        for c, words in {"signal": "events in the signal window",
                         "background": "events in the background window",
                         "net": "trap openings with protons", "poisson": "protons",
                         "direct": "protons, direct count",
                         "poisson_ratio": "proton rate / (α + t) rate",
                         "direct_ratio": "proton rate / (α + t) rate, direct count",
                         "peak_kev": "peak (keV)", "peak_fwhm_kev": "FWHM (keV)"}.items():
            out[f"{m}_{c}"] = words[0].upper() + words[1:]
    out |= {"run": "Run number", "series": "Series number",
            "ratio": "Alpha / triton",
            "alpha": "Alphas", "triton": "Tritons", "monitor": "α + t", "alphas": "Alphas",
            "tritons": "Tritons", "alpha_plus_triton": "α + t", "records": "Events",
            "rate": "α + t rate (1/s)", "trap_length_cm": "Trap length (cm)",
            "central_electrodes": "Central electrodes", "trapping_time_ms": "Trapping time (ms)"}
    return out


tables: dict[str, pd.DataFrame] = {}
layers: list[dict] = []
if source == "own":
    kinds = p.table_names()
    layers = recipe.setdefault("layers", [{"table": next(iter(kinds)), "kind": "Histogram"}])
    numbers = [int(v) for v in s.series_info()["series"]]
    a, b = st.columns([1, 2])
    with a:
        scopes = {"one": f"Series {s.active_series()}", "all": "All series"}
        scope = s.control(st.selectbox, "Rows from", "own_series", "one", options=scopes,
                          format_func=scopes.get)
    chosen = [s.active_series()] if scope == "one" else numbers
    for layer in layers:
        if layer.get("table") not in kinds:
            layer["table"] = next(iter(kinds))
    for kind in {layer["table"] for layer in layers}:
        tables[kind] = p.table(kind, numbers if kind in p.WHOLE_TABLES else chosen)

# --- Figure -----------------------------------------------------------------

size = recipe.get("size")
if size and E.canvas(size)[0] > 660:  # a wide plot gets the whole page
    left, right = st.container(), st.container()
else:
    left, right = st.columns([1.75, 1], gap="large")
base, remarks = None, []
if source == "own":
    with right, st.container(border=True):
        st.markdown("**Data**")
        for i, layer in enumerate(list(layers)):
            with st.expander(f"Layer {i + 1}", expanded=i == len(layers) - 1):
                layer_panel(layer, i, kinds, i == 0)
        if len(layers) < 6 and layers[0]["kind"] not in ("2-D histogram", "3-D surface"):
            st.button("Add a layer", key="layer_add", icon=":material/add:",
                      on_click=lambda: layers.append(copy.deepcopy(layers[-1])))
    try:
        for layer in layers:
            tables.setdefault(layer["table"], p.table(layer["table"], chosen))
        base, remarks = E.build(layers, tables, column_labels())
    except (ValueError, KeyError) as error:
        left.error(str(error))
else:
    base = ready[plot].build()
    if base is None:
        left.info("There are no data for this plot with the choices on the left.")
if base is None:
    st.stop()
for text in remarks:
    left.caption(text)

flat = not any(t.type == "surface" for t in base.data)
title, subtitle = E.title_parts(base)
looks = recipe.setdefault("looks", {})
items: list[dict] = recipe.setdefault("items", [])


def with_handles(fig: go.Figure, x: str, y: str) -> go.Figure:
    """Invisible points, so that a box can be drawn on any kind of plot."""
    now = [E.axis_state(fig, x), E.axis_state(fig, y)]
    ends = []
    for state, name in zip(now, (x, y), strict=True):
        if state["words"]:
            return fig
        low, high = state["low"], state["high"]
        if low is None:
            values = [np.asarray(getattr(t, name[0]), dtype=object) for t in fig.data
                      if (getattr(t, f"{name[0]}axis", None) or name[0]) == name
                      and getattr(t, name[0], None) is not None]
            values = pd.to_numeric(pd.Series(np.concatenate(values)), errors="coerce").dropna()
            if state["log"]:
                values = values[values > 0]
            if values.empty:
                return fig
            low, high = float(values.min()), float(values.max())
        ends.append(np.geomspace(low, high, 60) if state["log"] and low > 0
                    else np.linspace(low, high, 60))
    a, b = np.meshgrid(*ends)
    fig.add_scatter(x=a.ravel(), y=b.ravel(), mode="markers", xaxis=x, yaxis=y, hoverinfo="skip",
                    marker={"size": 3, "opacity": 0}, showlegend=False,
                    selected={"marker": {"opacity": 0}}, unselected={"marker": {"opacity": 0}})
    for trace in fig.data[:-1]:
        if trace.type in ("scatter", "scattergl", "bar"):
            # Points outside the box should not fade.
            own = trace.marker.opacity if isinstance(trace.marker.opacity, (int, float)) else 1
            trace.unselected = {"marker": {"opacity": own}}
    return fig


def add(item: dict) -> None:
    items.append(item)
    s.put("editor:selection", s.get("editor:selection", 0) + 1)


def limits(fig, name: str) -> tuple[float, float]:
    """Ends of an axis, for the starting position of a new item."""
    state = E.axis_state(fig, name)
    if state["low"] is not None:
        return state["low"], state["high"]
    values = []
    for t in fig.data:
        if (getattr(t, f"{name[0]}axis", None) or name[0]) == name:
            v = pd.to_numeric(pd.Series(np.ravel(getattr(t, name[0], None))), errors="coerce")
            values.append(v.dropna())
    all_values = pd.concat(values) if values else pd.Series([0.0, 1.0])
    if state["log"]:
        all_values = all_values[all_values > 0]
    return (float(all_values.min()), float(all_values.max())) if len(all_values) else (0.0, 1.0)


names = E.axis_names(base) if flat else []
xs, ys = [n for n in names if n[0] == "x"], [n for n in names if n[0] == "y"]


def axis_label(fig, name: str) -> str:
    text = E.axis_state(fig, name)["title"].replace("<br>", " ")
    same = [n for n in names if n[0] == name[0]
            and E.axis_state(fig, n)["title"].replace("<br>", " ") == text]
    number = f" ({same.index(name) + 1})" if len(same) > 1 else ""
    return (text[:44] or "No name") + number


def main_axes(fig) -> tuple[str, str]:
    """Axes of the map or, without one, of the first curve."""
    trace = next((t for t in fig.data if t.type == "heatmap"), fig.data[0])
    return trace.xaxis or "x", trace.yaxis or "y"


with right:
    tab_text, tab_axes, tab_curves, tab_items, tab_size = st.tabs(
        ["Text", "Axes", "Curves", "Draw", "Size"])

with tab_text:
    knob(st.text_input, "Title", looks, "title", looks.get("title", title))
    knob(st.text_input, "Second line", looks, "subtitle", looks.get("subtitle", subtitle))
    knob(st.selectbox, "Font", looks, "font", looks.get("font", E.FONTS[0]), options=E.FONTS,
         format_func=lambda f: f.split(",")[0])
    a, b = st.columns(2)
    sizes = {"title_pt": ("Title size (pt)", 13.5), "label_pt": ("Axis names (pt)", 11.5),
             "tick_pt": ("Axis numbers (pt)", 10.5), "legend_pt": ("Legend (pt)", 9.5),
             "note_pt": ("Notes and boxes (pt)", 9.5)}
    printed = size.get("letters", 1.0) if size else 1.0
    for i, (key, (words, start)) in enumerate(sizes.items()):
        with (a, b)[i % 2]:
            knob(st.number_input, words, looks, key,
                 float(looks.get(key) or round(start * printed, 1)), min_value=3.0,
                 max_value=60.0, step=0.5, format="%.1f")
    with b:
        knob(st.toggle, "Show notes and boxes", looks, "notes", looks.get("notes", True))
    choices = ["As it is", *E.LEGENDS]

    def place_legend():
        if looks.get("legend") == "As it is":
            looks.pop("legend")

    knob(st.selectbox, "Legend", looks, "legend", looks.get("legend", "As it is"),
         options=choices, after=place_legend)

with tab_axes:
    if not flat:
        scene = recipe.setdefault("scene", {})
        for key, words in (("xaxis", "First axis"), ("yaxis", "Second axis"),
                           ("zaxis", "Vertical axis")):
            now = base.layout.scene[key].title.text or ""
            knob(st.text_input, f"Name of the {words.lower()}", scene, key, scene.get(key, now))
    else:
        axes = recipe.setdefault("axes", {})
        named = {n: f"{'Horizontal' if n[0] == 'x' else 'Vertical'}: {axis_label(base, n)}"
                 for n in names}
        name = st.selectbox("Axis", names, format_func=named.get, key=f"axis:{target}:{version}")
        change = axes.setdefault(name, {})
        state = E.axis_state(base, name)
        knob(st.text_input, "Name of the axis", change, "title",
             change.get("title", state["title"]))
        if not state["words"]:
            shown = {k: change.get(k, state[k]) for k in ("low", "high")}
            a, b = st.columns(2)
            for place, key, words in ((a, "low", "From"), (b, "high", "To")):
                with place:
                    knob(st.number_input, words, change, key, shown[key], format="%g",
                         placeholder="auto",
                         after=lambda change=change, shown=shown, key=key: change.setdefault(
                             "low" if key == "high" else "high",
                             shown["low" if key == "high" else "high"]))
            a, b = st.columns(2)
            with a:
                knob(st.toggle, "Logarithmic", change, "log", change.get("log", state["log"]))
            with b:
                knob(st.toggle, "Grid lines", change, "grid", change.get("grid", state["grid"]))
        if st.button("Reset this axis", key=f"axis_reset:{name}", type="tertiary"):
            axes.pop(name, None)
            renew()
            st.rerun()

with tab_curves:
    curves = recipe.setdefault("curves", {})
    labels = E.curve_names(base)
    index = st.selectbox("Curve", range(len(labels)), format_func=lambda i: labels[i],
                         key=f"curve:{target}:{version}") if labels else None
    if index is not None:
        trace = base.data[index]
        change = curves.setdefault(str(index), {})
        now = E.curve_state(trace) | change
        if trace.type in ("heatmap", "surface"):
            maps = ["As it is", *F.COLOR_MAPS]

            def recolor():
                if recipe.get("colors") == "As it is":
                    recipe.pop("colors")

            knob(st.selectbox, "Colors", recipe, "colors", recipe.get("colors", "As it is"),
                 options=maps, after=recolor)
        else:
            knob(st.text_input, "Name in the legend", change, "name", now["name"])
            a, b = st.columns(2)
            with a:
                knob(st.toggle, "Show the curve", change, "show", now["show"])
                knob(st.color_picker, "Color", change, "color", now["color"])
            with b:
                knob(st.toggle, "Show in the legend", change, "legend", now["legend"])
                knob(st.slider, "Opacity", change, "opacity", now["opacity"], min_value=0.05,
                     max_value=1.0, step=0.05)
            if trace.type in ("scatter", "scattergl"):
                a, b = st.columns(2)
                with a:
                    knob(st.toggle, "Line", change, "lines", now["lines"])
                    knob(st.number_input, "Line width", change, "width", now["width"],
                         min_value=0.2, max_value=20.0, step=0.2, format="%.1f")
                    knob(st.selectbox, "Line style", change, "dash", now["dash"],
                         options=E.DASHES)
                with b:
                    knob(st.toggle, "Markers", change, "markers", now["markers"])
                    knob(st.number_input, "Marker size", change, "size", now["size"],
                         min_value=1.0, max_value=60.0, step=0.5, format="%.1f")
                    knob(st.selectbox, "Marker", change, "symbol", now["symbol"],
                         options=E.SYMBOLS)
                knob(st.toggle, "Fill down to zero", change, "fill", now["fill"])

with tab_items:
    if not flat:
        st.info("Areas, lines and text work on flat plots.")
    else:
        first_x, first_y = main_axes(base)
        a, b = st.columns(2)
        with a:
            on_x = st.selectbox("Horizontal axis", xs, index=xs.index(first_x),
                                format_func=lambda n: axis_label(base, n),
                                key=f"on_x:{target}") if len(xs) > 1 else xs[0]
        with b:
            on_y = st.selectbox("Vertical axis", ys, index=ys.index(first_y),
                                format_func=lambda n: axis_label(base, n),
                                key=f"on_y:{target}") if len(ys) > 1 else ys[0]
        x0, x1 = limits(base, on_x)
        y0, y1 = limits(base, on_y)

        def between(low, high, part, log):
            return float(low * (high / low) ** part) if log and low > 0 else float(
                low + part * (high - low))

        log_x, log_y = E.axis_state(base, on_x)["log"], E.axis_state(base, on_y)["log"]
        spot = {"x_axis": on_x, "y_axis": on_y,
                "x0": between(x0, x1, 0.35, log_x), "x1": between(x0, x1, 0.55, log_x),
                "y0": between(y0, y1, 0.5, log_y), "y1": between(y0, y1, 0.75, log_y)}
        a, b, c = st.columns(3)
        a.button("Area", key="add_area", icon=":material/add:", width="stretch", on_click=add,
                 args=({"kind": "area", "color": "#ffb000", "opacity": 0.25, "whole_y": True,
                        "text": "", **spot},))
        b.button("Line", key="add_line", icon=":material/add:", width="stretch", on_click=add,
                 args=({"kind": "line", "color": "#d7191c", "edge": 2.0, "dash": "dash",
                        "text": "", **spot},))
        c.button("Text", key="add_text", icon=":material/add:", width="stretch", on_click=add,
                 args=({"kind": "text", "color": "#111111", "text": "My text", "arrow": True,
                        "size": 12.0, **spot},))
        st.caption("You can also draw a box on the plot with the mouse and turn it into an area.")
        words = {"area": "Area", "line": "Line", "text": "Text"}
        for i, item in enumerate(items):
            head = f"{words[item['kind']]} {i + 1}" + (f": {item['text'][:24]}"
                                                       if item.get("text") else "")
            with st.expander(head, expanded=i == len(items) - 1):
                if item["kind"] == "text":
                    knob(st.text_area, "Text", item, "text", item["text"], height=68)
                    a, b = st.columns(2)
                    with a:
                        knob(st.number_input, "Horizontal position", item, "x0",
                             float(item["x0"]), format="%g")
                    with b:
                        knob(st.number_input, "Vertical position", item, "y0",
                             float(item["y0"]), format="%g")
                    a, b = st.columns(2)
                    with a:
                        knob(st.toggle, "Arrow", item, "arrow", item.get("arrow", False))
                        knob(st.toggle, "Frame", item, "frame", item.get("frame", False))
                    with b:
                        knob(st.number_input, "Turned by (°)", item, "angle",
                             int(item.get("angle", 0)), min_value=-180, max_value=180, step=5)
                    if item.get("arrow"):
                        with a:
                            knob(st.slider, "Text to the right of the tip", item, "dx",
                                 int(item.get("dx", 40)), min_value=-300, max_value=300)
                        with b:
                            knob(st.slider, "Text below the tip", item, "dy",
                                 int(item.get("dy", -40)), min_value=-300, max_value=300)
                else:
                    if item["kind"] == "area":
                        a, b = st.columns(2)
                        with a:
                            knob(st.toggle, "Full width", item, "whole_x",
                                 item.get("whole_x", False))
                        with b:
                            knob(st.toggle, "Full height", item, "whole_y",
                                 item.get("whole_y", True))
                    a, b = st.columns(2)
                    for key, place, title_ in (("x0", a, "Left"), ("x1", b, "Right"),
                                               ("y0", a, "Lower"), ("y1", b, "Upper")):
                        if item["kind"] == "area" and item.get(
                                f"whole_{key[0]}", key[0] == "y"):
                            continue
                        if item["kind"] == "line":
                            title_ = {"x0": "Start, horizontal", "y0": "Start, vertical",
                                      "x1": "End, horizontal", "y1": "End, vertical"}[key]
                        with place:
                            knob(st.number_input, title_, item, key, float(item[key]),
                                 format="%g")
                    knob(st.text_input, "Text", item, "text", item.get("text", ""))
                    a, b = st.columns(2)
                    with a:
                        if item["kind"] == "area":
                            knob(st.slider, "Opacity", item, "opacity",
                                 float(item.get("opacity", 0.25)), min_value=0.05,
                                 max_value=1.0, step=0.05)
                        else:
                            knob(st.selectbox, "Line style", item, "dash",
                                 item.get("dash", "solid"), options=E.DASHES)
                    with b:
                        knob(st.number_input, "Edge width" if item["kind"] == "area"
                             else "Line width", item, "edge", float(item.get("edge", 0.0)),
                             min_value=0.0, max_value=12.0, step=0.5, format="%.1f")
                a, b, c = st.columns([1, 1, 1.2], vertical_alignment="bottom")
                with a:
                    knob(st.color_picker, "Color", item, "color", item["color"])
                with b:
                    knob(st.color_picker, "Text color", item, "text_color",
                         item.get("text_color", "#111111"))
                with c:
                    knob(st.number_input, "Text size (pt)", item, "size",
                         float(item.get("size", 10.0)), min_value=4.0, max_value=60.0, step=0.5,
                         format="%.1f")
                if item["kind"] == "area":
                    knob(st.toggle, "In front of the data", item, "front",
                         item.get("front", False))
                if st.button("Remove", key=f"item_off:{version}:{i}", icon=":material/delete:",
                             type="tertiary"):
                    items.pop(i)
                    renew()
                    st.rerun()

with tab_size:
    def choose_size():
        words = st.session_state[f"size:{target}:{version}"]
        for key in sizes:
            looks.pop(key, None)
        if words == "Screen":
            recipe.pop("size", None)
        else:
            width, height, letters = E.SIZES[words]
            recipe["size"] = {"width": width, "height": height, "letters": letters,
                              "name": words}

    st.session_state[f"size:{target}:{version}"] = size.get("name", "Screen") if size else "Screen"
    st.selectbox("Where the plot will be used", ["Screen", *E.SIZES],
                 key=f"size:{target}:{version}", on_change=choose_size)
    if size:
        a, b = st.columns(2)
        with a:
            knob(st.number_input, "Width (cm)", size, "width", float(size["width"]),
                 min_value=4.0, max_value=120.0, step=0.5, format="%.1f")
        with b:
            knob(st.number_input, "Height (cm)", size, "height", float(size["height"]),
                 min_value=3.0, max_value=120.0, step=0.5, format="%.1f")
        knob(st.slider, "Letters and lines, compared with the screen", size, "letters",
             float(size["letters"]), min_value=0.3, max_value=3.0, step=0.02,
             help="Larger letters leave less room for the data.")
        st.caption("The image has exactly this size. The screen shows it larger or smaller.")
    dpi = s.control(st.select_slider, "Dots per inch of the PNG image", "editor:dpi", 600,
                    options=[150, 300, 600, 900, 1200])

try:
    figure = E.apply(base, recipe)
except (ValueError, KeyError) as error:
    left.error(str(error))
    figure = go.Figure(base)

with left:
    shown = go.Figure(figure)
    box = None
    if flat:
        x, y = (on_x, on_y)
        shown = with_handles(shown, x, y)
        event = st.plotly_chart(
            shown, theme=None, width="content" if size else "stretch",
            key=f"editor_plot:{target}:{s.get('editor:selection', 0)}", on_select="rerun",
            selection_mode="box", config={"displaylogo": False,
                                          "modeBarButtonsToRemove": ["lasso2d"]})
        found = event.selection.get("box", []) if event else []
        box = found[-1] if found else None
    else:
        st.plotly_chart(shown, theme=None, width="content" if size else "stretch",
                        key=f"editor_plot:{target}", config={"displaylogo": False})
    if box and box.get("x") and box.get("y"):
        (bx0, bx1), (by0, by1) = sorted(box["x"]), sorted(box["y"])
        new = {"kind": "area", "color": "#ffb000", "opacity": 0.25, "text": "",
               "x_axis": box.get("xref", "x"), "y_axis": box.get("yref", "y"), "x0": float(bx0),
               "x1": float(bx1), "y0": float(by0), "y1": float(by1)}
        st.markdown(f"Box from {bx0:.4g} to {bx1:.4g} and from {by0:.4g} to {by1:.4g}")
        a, b, c, d = st.columns(4)
        a.button("Color the box", key="box_area", on_click=add, width="stretch",
                 args=({**new, "whole_y": False},))
        b.button("Color its full height", key="box_tall", on_click=add, width="stretch",
                 args=({**new, "whole_y": True},))
        c.button("Write next to it", key="box_text", on_click=add, width="stretch",
                 args=({**new, "kind": "text", "text": "My text", "arrow": True, "size": 12.0,
                        "color": "#111111", "x0": (bx0 + bx1) / 2, "y0": by1},))

        def zoom():
            recipe.setdefault("axes", {}).setdefault(new["x_axis"], {}).update(low=bx0, high=bx1)
            recipe["axes"].setdefault(new["y_axis"], {}).update(low=by0, high=by1)
            s.put("editor:selection", s.get("editor:selection", 0) + 1)
            renew()

        d.button("Zoom to it", key="box_zoom", on_click=zoom, width="stretch")
    elif flat:
        st.caption("Choose Box Select above the plot and drag the mouse to mark an area.")

    st.markdown("**Download**")
    cells = st.columns([1, 1, 1, 1.5])
    mark = (target, E.to_json(recipe), dpi, s.data().token, s.active_series(), s.method(),
            repr(figure.layout.title.text))
    for column, (mime, words) in zip(cells, TYPE.items(), strict=False):
        if column.button(f"Make {words}", key=f"make_{words}", width="stretch"):
            with st.spinner("Drawing the image"):
                try:
                    st.session_state["editor_image"] = (
                        mark, words.lower(), mime,
                        low_memory.picture(figure, words.lower(), dpi, size))
                except Exception as error:  # noqa: BLE001
                    st.error(f"The image could not be made. {error}")
    image = st.session_state.get("editor_image")
    if image and image[0] == mark:
        _, ending, mime, content = image
        cells[3].download_button(f"Download the {ending.upper()} ({len(content) / 1e6:.2f} MB)",
                                 content, f"{plot}.{ending}", mime, type="primary",
                                 icon=":material/download:", width="stretch")
    a, b, c = st.columns([1.2, 1.2, 1.6], vertical_alignment="center")
    a.download_button("Save this design", E.to_json({**recipe, "source": plot}),
                      f"{plot}.json", "application/json", icon=":material/download:",
                      help="A small file with every change. Open it later and go on.")
    if b.button("Undo all changes", key="reset_recipe", icon=":material/restart_alt:"):
        set_recipe({})
        st.rerun()
    if source == "program":
        with c:
            s.control(st.toggle, "Use the changes on the other pages too",
                      f"recipe_on:{target}", True)
    with st.expander("Open a saved design", icon=":material/upload:"):
        sent = st.file_uploader("Design file", type=["json"], key="recipe_file")
        if sent is not None and st.button("Use this design", key="use_recipe"):
            try:
                new = E.from_json(sent.getvalue().decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as error:
                st.error(f"This file cannot be used. {error}")
            else:
                came = new.pop("source", None)
                if "layers" in new:
                    s.put("editor:source", "own")
                    s.put("recipe:own", new)
                    s.put("version:own", s.get("version:own", 0) + 1)
                    st.rerun()
                elif came in ready:
                    s.put("editor:source", "program")
                    s.put("editor:plot", came)
                    name = p.recipe_name(came)
                    s.put(f"recipe:{name}", new)
                    s.put(f"version:{name}", s.get(f"version:{name}", 0) + 1)
                    st.rerun()
                else:
                    st.error("The plot of this design needs other files than the ones loaded.")
