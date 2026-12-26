"""Change any figure, or make a new one from the columns of a table.

A figure is described by a recipe, a plain dictionary that can be saved as a
JSON file and used again. The recipe holds only what was changed.
"""

from __future__ import annotations

import copy
import io
import json
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from PIL import Image
from scipy.optimize import curve_fit

from . import figures as F
from .extraction import gaussian
from .lifetime import fit_line

PT = 96 / 72  # screen pixels in one point
CM = 96 / 2.54  # screen pixels in one centimeter
FONTS = ("Helvetica, Arial, sans-serif", "Times New Roman, Times, serif",
         "Computer Modern, CMU Serif, serif", "Courier New, monospace")
# Width and height in cm, and how much smaller the letters are than on the screen.
SIZES = {
    "One journal column": (8.6, 8.0, 0.58),
    "One and a half columns": (12.9, 10.0, 0.70),
    "Two journal columns": (17.8, 11.5, 0.75),
    "Dissertation page": (15.0, 11.0, 0.72),
    "Slide": (25.4, 14.3, 1.15),
    "Poster panel": (38.0, 26.0, 1.70),
}


def canvas(size: dict) -> tuple[int, int]:
    """Pixels to lay the plot out on. The image is then scaled to its size in cm."""
    scale = size.get("letters", 1.0)
    return round(size["width"] * CM / scale), round(size["height"] * CM / scale)


DASHES = ("solid", "dash", "dot", "dashdot", "longdash")
SYMBOLS = ("circle", "square", "diamond", "triangle-up", "triangle-down", "cross", "x", "star",
           "circle-open", "square-open", "diamond-open")
LEGENDS = {
    "Top right": (0.985, "right", 0.975, "top"), "Top left": (0.015, "left", 0.975, "top"),
    "Bottom right": (0.985, "right", 0.025, "bottom"),
    "Bottom left": (0.015, "left", 0.025, "bottom"),
    "Right of the plot": (1.02, "left", 1.0, "top"), "Below the plot": None, "No legend": None,
}


# --- What a figure holds ----------------------------------------------------


def axis_names(fig: go.Figure) -> list[str]:
    """Names such as x, y, x2 and y2 of all axes with a frame."""
    names = [k.replace("axis", "") for k in fig.to_plotly_json()["layout"]
             if re.fullmatch(r"[xy]axis\d*", k)]
    return sorted(names, key=lambda n: (int(n[1:] or 1), n[0]))


def _axis(fig, name):
    return fig.layout[f"{name[0]}axis{name[1:]}"]


def axis_state(fig: go.Figure, name: str) -> dict:
    """Title, range and scale of one axis, in the units on the plot."""
    axis = _axis(fig, name)
    log = axis.type == "log"
    low, high = axis.range if axis.range else (None, None)
    numbers = all(isinstance(v, (int, float, np.number)) for v in (low, high))
    if log and numbers:
        low, high = 10.0**low, 10.0**high
    return {"title": axis.title.text or "", "log": log, "words": axis.type == "category",
            "low": float(low) if numbers else None, "high": float(high) if numbers else None,
            "grid": bool(axis.showgrid)}


def title_parts(fig: go.Figure) -> tuple[str, str]:
    text = fig.layout.title.text or ""
    match = re.match(r"<b>(.*?)</b>(?:<br><span[^>]*>(.*?)</span>)?$", text, re.DOTALL)
    return (match.group(1), match.group(2) or "") if match else (text, "")


def curve_names(fig: go.Figure) -> list[str]:
    """A label for each curve, also for those without a name in the legend."""
    out = []
    for i, trace in enumerate(fig.data, start=1):
        words = {"heatmap": "Color map", "surface": "Surface", "bar": "Bars"}
        out.append(f"{i}. {trace.name or words.get(trace.type, 'Curve')}")
    return out


def curve_state(trace) -> dict:
    """The looks of one curve that can be changed."""
    line, marker = getattr(trace, "line", None), getattr(trace, "marker", None)
    mode = trace.mode or "" if trace.type in ("scatter", "scattergl") else ""
    color = None
    for part in ((line, marker) if "lines" in mode else (marker, line)):
        value = getattr(part, "color", None)
        if isinstance(value, str):
            color = _hex(value)
            break
    return {
        "name": trace.name or "", "show": trace.visible is not False,
        "legend": trace.showlegend is not False, "color": color or "#1239b5",
        "lines": "lines" in mode, "markers": "markers" in mode,
        "width": float(getattr(line, "width", None) or 1.5) if line is not None else 1.5,
        "dash": (getattr(line, "dash", None) or "solid") if line is not None else "solid",
        "symbol": marker.symbol if marker is not None and isinstance(
            getattr(marker, "symbol", None), str) else "circle",
        "size": float(marker.size) if marker is not None and isinstance(
            getattr(marker, "size", None), (int, float)) else 8.0,
        "opacity": float(trace.opacity if trace.opacity is not None else 1.0),
        "fill": bool(getattr(trace, "fill", None) not in (None, "none")),
    }


def _hex(color: str) -> str:
    match = re.match(r"rgba?\((\d+),\s*(\d+),\s*(\d+)", color)
    if match:
        return "#" + "".join(f"{int(v):02x}" for v in match.groups())
    return color if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else "#111111"


# --- Changes ----------------------------------------------------------------


def apply(fig: go.Figure, recipe: dict) -> go.Figure:
    """Return a copy of the figure with the changes of the recipe."""
    fig = go.Figure(fig)
    looks = recipe.get("looks", {})
    title, subtitle = title_parts(fig)
    title, subtitle = looks.get("title", title), looks.get("subtitle", subtitle)
    font = looks.get("font", fig.layout.font.family)
    sizes = {k: looks.get(k) for k in ("title_pt", "label_pt", "tick_pt", "legend_pt", "note_pt")}
    size = recipe.get("size")
    if size:  # letter sizes are given as printed
        width, height = canvas(size)
        fig.update_layout(width=width, height=height)
        sizes = {k: v and v / size.get("letters", 1.0) for k, v in sizes.items()}
    height = fig.layout.height or 500
    big = (sizes["title_pt"] or 13.5) * PT
    text = f"<b>{title}</b>" if title else ""
    if subtitle:
        text += (f"<br><span style='font-size:{0.74 * big:.0f}px;color:{F.GRAY}'>"
                 f"{subtitle}</span>")
    fig.update_layout(font_family=font, title={"text": text, "font": {"size": big},
                                               "y": 1 - 16 / height})
    if not title and not subtitle:
        fig.update_layout(margin_t=26)
    if looks.get("background"):
        fig.update_layout(plot_bgcolor=looks["background"])

    for name in axis_names(fig):
        axis, change = _axis(fig, name), recipe.get("axes", {}).get(name, {})
        if sizes["tick_pt"]:
            powers = axis.type == "log" and axis.exponentformat == "power"
            axis.tickfont = {"size": sizes["tick_pt"] * PT / (F.POWER_TICKS if powers else 1)}
        if sizes["label_pt"]:
            axis.title.font = {"size": sizes["label_pt"] * PT}
        if "title" in change:
            axis.title.text = change["title"]
        if "log" in change and axis.type != "category":
            was = axis_state(fig, name)
            axis.type = "log" if change["log"] else "linear"
            axis.range = None
            if change["log"]:
                axis.dtick, axis.exponentformat = 1, "power"
                axis.tickformat = None
            else:
                axis.dtick = None
            if was["low"] is not None and not (change["log"] and was["low"] <= 0):
                ends = (was["low"], was["high"])
                axis.range = np.log10(ends) if change["log"] else ends
        if change.get("low") is not None and change.get("high") is not None:
            low, high = change["low"], change["high"]
            if low == high:
                raise ValueError(f"The {name} axis needs two different ends.")
            if axis.type == "log":
                if low <= 0 or high <= 0:
                    raise ValueError("A logarithmic axis needs ends above zero.")
                low, high = np.log10(low), np.log10(high)
            axis.range = [low, high]
        if "grid" in change:
            axis.showgrid = change["grid"]
            axis.gridcolor = "#d9dde5"
    for scene in ("scene",):
        words = recipe.get("scene", {})
        for key, value in words.items():
            fig.layout[scene][key].title.text = value

    for number, change in recipe.get("curves", {}).items():
        index = int(number)
        if index < len(fig.data):
            _restyle(fig.data[index], change)
    colors = recipe.get("colors")
    if colors:
        for trace in fig.data:
            if trace.type in ("heatmap", "surface"):
                trace.colorscale = F.COLOR_MAPS.get(colors, colors)
    if "legend" in looks:
        _place_legend(fig, looks["legend"])
    if sizes["legend_pt"]:
        fig.update_layout(legend_font_size=sizes["legend_pt"] * PT)
    if sizes["note_pt"]:
        for note in fig.layout.annotations:
            note.font.size = sizes["note_pt"] * PT
    if looks.get("notes") is False:
        fig.layout.annotations = ()
    for item in recipe.get("items", []):
        if item.get("show", True):
            _add_item(fig, item)
    return fig


def _restyle(trace, change: dict) -> None:
    if "name" in change:
        trace.name = change["name"]
    if "show" in change:
        trace.visible = bool(change["show"])
    if "legend" in change:
        trace.showlegend = bool(change["legend"])
    if "opacity" in change:
        trace.opacity = change["opacity"]
    if trace.type in ("scatter", "scattergl"):
        now = curve_state(trace)
        lines, markers = change.get("lines", now["lines"]), change.get("markers", now["markers"])
        if "lines" in change or "markers" in change:
            trace.mode = "+".join(["lines"] * lines + ["markers"] * markers) or "none"
        if "color" in change:
            trace.line.color = trace.marker.color = change["color"]
            if trace.error_y.array is not None:
                trace.error_y.color = change["color"]
            if trace.fill:
                trace.fillcolor = F._fade(change["color"], 0.25)
        if "width" in change:
            trace.line.width = change["width"]
        if "dash" in change:
            trace.line.dash = change["dash"]
        if "symbol" in change:
            trace.marker.symbol = change["symbol"]
        if "size" in change:
            trace.marker.size = change["size"]
        if "fill" in change and bool(trace.fill) != change["fill"]:
            trace.fill = "tozeroy" if change["fill"] else "none"
            if change["fill"]:
                trace.fillcolor = F._fade(_hex(trace.line.color or "#1239b5"), 0.25)
    elif trace.type == "bar" and "color" in change:
        trace.marker = {"color": F._fade(change["color"], 0.45),
                        "line": {"color": change["color"], "width": 1.6}}


def _place_legend(fig, place: str) -> None:
    fig.update_layout(showlegend=place != "No legend")
    if place == "No legend":
        return
    if place == "Below the plot":
        fig.update_layout(legend={**F.BOTTOM_LEGEND, "bgcolor": "rgba(255,255,255,0.9)"})
        fig.update_layout(margin_b=max(fig.layout.margin.b or 0, 118))
        return
    x, xanchor, y, yanchor = LEGENDS[place]
    fig.update_layout(legend={"orientation": "v", "x": x, "xanchor": xanchor, "y": y,
                              "yanchor": yanchor, "yref": "paper"})


def _position(fig, axis: str, value: float) -> float:
    """Annotations on a logarithmic axis are placed by the logarithm."""
    if _axis(fig, axis).type == "log":
        if value <= 0:
            raise ValueError("A position on a logarithmic axis must be above zero.")
        return float(np.log10(value))
    return value


def _add_item(fig, item: dict) -> None:
    """Colored area, line or text at a position on the plot."""
    x, y = item.get("x_axis", "x"), item.get("y_axis", "y")
    color, words = item.get("color", "#d7191c"), item.get("text", "")
    font = {"size": item.get("size", 10) * PT, "color": item.get("text_color", "#111111")}
    if item["kind"] == "area":
        whole_x, whole_y = item.get("whole_x", False), item.get("whole_y", True)
        box = {"x0": 0 if whole_x else item["x0"], "x1": 1 if whole_x else item["x1"],
               "y0": 0 if whole_y else item["y0"], "y1": 1 if whole_y else item["y1"],
               "xref": f"{x} domain" if whole_x else x, "yref": f"{y} domain" if whole_y else y}
        fig.add_shape(type="rect", **box, fillcolor=F._fade(color, item.get("opacity", 0.25)),
                      layer="above" if item.get("front") else "below",
                      line={"color": color, "width": item.get("edge", 0)})
        if words:
            middle = 0.5 if whole_x else (_position(fig, x, item["x0"])
                                          + _position(fig, x, item["x1"])) / 2
            top = 0.98 if whole_y else _position(fig, y, max(item["y0"], item["y1"]))
            fig.add_annotation(x=middle, y=top, xref=box["xref"], yref=box["yref"], text=words,
                               showarrow=False, yanchor="top", font=font)
    elif item["kind"] == "line":
        fig.add_shape(type="line", x0=item["x0"], x1=item["x1"], y0=item["y0"], y1=item["y1"],
                      xref=x, yref=y, line={"color": color, "width": item.get("edge", 2),
                                            "dash": item.get("dash", "solid")})
        if words:
            fig.add_annotation(x=_position(fig, x, item["x1"]), y=_position(fig, y, item["y1"]),
                               xref=x, yref=y, text=words, showarrow=False, yanchor="bottom",
                               font=font)
    elif item["kind"] == "text":
        arrow = item.get("arrow", False)
        place = {"x": _position(fig, x, item["x0"]), "y": _position(fig, y, item["y0"]),
                 "xref": x, "yref": y}
        if arrow:
            place |= {"ax": item.get("dx", 40), "ay": item.get("dy", -40)}
        frame = {"bordercolor": F.INK, "borderwidth": 1, "borderpad": 5,
                 "bgcolor": "rgba(255,255,255,0.92)"} if item.get("frame") else {}
        fig.add_annotation(**place, **frame, text=words.replace("\n", "<br>"), showarrow=arrow,
                           arrowhead=2, arrowwidth=1.4, arrowcolor=color, align="left",
                           textangle=item.get("angle", 0), font=font)
    else:
        raise ValueError(f"Unknown item {item['kind']}")


def to_json(recipe: dict) -> str:
    return json.dumps(recipe, indent=2, ensure_ascii=False)


def from_json(text: str) -> dict:
    recipe = json.loads(text)
    if not isinstance(recipe, dict) or not set(recipe) <= {
        "source", "layers", "looks", "axes", "scene", "curves", "colors", "items", "size", "frame",
    }:
        raise ValueError("This file does not hold a plot from this program.")
    return recipe


def image(fig: go.Figure, kind: str, dpi: int = 600, size: dict | None = None) -> bytes:
    """The figure as PNG, SVG or PDF. The dots per inch matter for PNG only."""
    letters = size.get("letters", 1.0) if size else 1.0
    scale = letters * (dpi / 96 if kind == "png" else 1)
    made = fig.to_image(format=kind, width=fig.layout.width or 1000,
                        height=fig.layout.height or 500, scale=scale)
    if kind != "png":
        return made
    # Written into the file, so that a text program places it at the right size.
    out = io.BytesIO()
    Image.open(io.BytesIO(made)).save(out, "PNG", dpi=(dpi, dpi))
    return out.getvalue()


# --- New plots from a table -------------------------------------------------

KINDS = ("Histogram", "Points", "Line", "Points and line", "2-D histogram", "3-D surface")
RULES = {"=": "eq", "≠": "ne", "<": "lt", "≤": "le", ">": "gt", "≥": "ge"}
PALETTE = (F.BLUE, F.RED, F.GREEN, "#d98200", "#8e3bb0", F.BROWN, "#008aa0", F.PINK, "#4b4b4b")
MOST_POINTS = 20_000


def keep_rows(table: pd.DataFrame, rules: list[dict]) -> pd.DataFrame:
    """Apply conditions such as spec_window = signal and spec_energy_kev > 10."""
    for rule in rules:
        column, sign, value = rule.get("column"), rule.get("sign", "="), rule.get("value")
        if not column or value in (None, ""):
            continue
        if column not in table:
            raise ValueError(f"The table has no column {column}.")
        values = table[column]
        if pd.api.types.is_bool_dtype(values):
            values, value = values.astype(int), {"true": 1, "false": 0}.get(
                str(value).lower(), value)
        if pd.api.types.is_numeric_dtype(values):
            try:
                value = float(value)
            except ValueError as error:
                raise ValueError(f"{column} is a number, so compare it with one.") from error
        elif sign not in ("=", "≠"):
            raise ValueError(f"{column} holds words. Use = or ≠.")
        table = table[getattr(values, RULES[sign])(value)]
    return table


def build(layers: list[dict], tables: dict[str, pd.DataFrame], labels: dict[str, str]):
    """Draw the layers. Returns the figure and remarks for the reader."""
    fig, remarks = go.Figure(), []
    used = 0
    for layer in layers:
        table = keep_rows(tables[layer["table"]], layer.get("rules", []))
        group = layer.get("group")
        parts = [("", table)]
        if group:
            values = sorted(table[group].dropna().unique())
            if len(values) > len(PALETTE):
                remarks.append(f"Only the first {len(PALETTE)} values of {group} are drawn.")
            parts = [(f"{group} {v}", table[table[group] == v]) for v in values[: len(PALETTE)]]
        for word, part in parts:
            name = " ".join(w for w in (layer.get("name", ""), word) if w)
            color = PALETTE[used % len(PALETTE)]
            used += 1
            _draw(fig, layer, part, name or layer["x"], color, labels, remarks)
    first = layers[0]
    flat = first["kind"] != "3-D surface"
    y = first.get("y") if first["kind"] not in ("Histogram",) else None
    if flat:
        fig.update_xaxes(**F._axis(title={"text": labels.get(first["x"], first["x"])}))
        fig.update_yaxes(**F._axis(title={"text": labels.get(y, y) if y else "Counts"}))
        if first["kind"] == "Histogram":
            top = max((np.nanmax(t.y) for t in fig.data if t.y is not None and len(t.y)),
                      default=1)
            fig.update_yaxes(range=[0, 1.2 * top])
        elif "istogram" not in first["kind"]:
            _room_above(fig, any(layer.get("fit", "None") != "None" for layer in layers))
    title = first.get("title") or (f"{_short(labels, y)} against {_low(_short(labels, first['x']))}"
                                   if y else _short(labels, first["x"]))
    F._finish(fig, title, "", 520, showlegend=len(fig.data) > 1)
    return fig, remarks


def _room_above(fig, box: bool) -> None:
    """Leave space for the legend and the fit results."""
    ends = []
    for trace in fig.data:
        y = np.asarray(trace.y, float)
        sd = np.asarray(trace.error_y.array, float) if trace.error_y.array is not None else 0.0
        ends += [y - sd, y + sd]
    values = np.concatenate(ends)
    values = values[np.isfinite(values)]
    low, high = float(values.min()), float(values.max())
    span = (high - low) or abs(high) or 1.0
    fig.update_yaxes(range=[low - 0.06 * span, high + (0.42 if box else 0.12) * span])


def _short(labels, column) -> str:
    text = labels.get(column, str(column))
    return re.sub(r"\s*\([^)]*\)$", "", text)


def _low(text: str) -> str:
    """Small first letter inside a title, but not for FWHM and the like."""
    return text[0].lower() + text[1:] if text[1:2].islower() else text


def _draw(fig, layer, table, name, color, labels, remarks) -> None:
    kind, x = layer["kind"], layer["x"]
    a = pd.to_numeric(table[x], errors="coerce").to_numpy(float)
    if kind == "Histogram":
        a = a[np.isfinite(a)]
        if not len(a):
            raise ValueError(f"No numbers are left in {x} after the conditions.")
        low, high = _ends(layer, a, "low", "high")
        edges = np.linspace(low, high, int(layer.get("bins", 200)) + 1)
        counts, _ = np.histogram(a, edges)
        px, py = F._steps(edges, counts)
        fig.add_scatter(x=px, y=py, mode="lines", name=name, fill="tozeroy",
                        line={"color": color, "width": 1.5}, fillcolor=F._fade(color, 0.2))
        middle = (edges[1:] + edges[:-1]) / 2
        _fit(fig, layer, middle, counts, np.sqrt(np.maximum(counts, 1)), name)
        return
    y = layer.get("y")
    if not y:
        raise ValueError("Choose a column for the vertical axis.")
    b = pd.to_numeric(table[y], errors="coerce").to_numpy(float)
    good = np.isfinite(a) & np.isfinite(b)
    if not good.any():
        raise ValueError(f"No numbers are left in {x} and {y} after the conditions.")
    if kind in ("2-D histogram", "3-D surface"):
        a, b = a[good], b[good]
        bins = int(layer.get("bins", 200))
        ex = np.linspace(*_ends(layer, a, "low", "high"), bins + 1)
        ey = np.linspace(*_ends(layer, b, "y_low", "y_high"), bins + 1)
        counts, _, _ = np.histogram2d(b, a, bins=(ey, ex))
        mx, my = (ex[1:] + ex[:-1]) / 2, (ey[1:] + ey[:-1]) / 2
        if kind == "2-D histogram":
            fig.add_trace(F._density(counts, mx, my, F.HEAT, "%{x:.4g}, %{y:.4g}"))
            fig.data[-1].name = name
            return
        fig.add_surface(x=mx, y=my, z=np.log10(counts + 1), customdata=counts, colorscale="Turbo",
                        name=name, colorbar={"title": {"text": "log<sub>10</sub>(counts + 1)",
                                                       "side": "right"}, "len": 0.7},
                        hovertemplate="%{x:.4g}, %{y:.4g}: %{customdata:.0f}<extra></extra>")
        fig.update_layout(scene={
            "xaxis": {"title": {"text": labels.get(x, x)}},
            "yaxis": {"title": {"text": labels.get(y, y)}},
            "zaxis": {"title": {"text": "log<sub>10</sub>(counts + 1)"}},
            "aspectratio": {"x": 1.3, "y": 1.1, "z": 0.7}})
        return
    index = np.flatnonzero(good)
    if len(index) > MOST_POINTS:
        remarks.append(f"{name}: {MOST_POINTS:,} of {len(index):,} points are drawn, chosen at "
                       "random. A 2-D histogram shows all of them.")
        index = np.sort(np.random.default_rng(1).choice(index, MOST_POINTS, replace=False))
    if "ine" in kind:
        index = index[np.argsort(a[index], kind="stable")]
    error = layer.get("error")
    sd = pd.to_numeric(table[error], errors="coerce").to_numpy(float) if error else None
    crowd = len(index) > 1500
    fig.add_scatter(
        x=a[index], y=b[index], name=name,
        mode={"Points": "markers", "Line": "lines"}.get(kind, "lines+markers"),
        marker={"color": color, "size": 3 if crowd else 8}, line={"color": color, "width": 1.6},
        error_y=None if sd is None else {"type": "data", "array": sd[index], "color": color,
                                         "thickness": 1.3, "width": 4})
    weight = sd[index] if sd is not None else np.ones(len(index))
    _fit(fig, layer, a[index], b[index], weight, name, known=sd is not None)


def _ends(layer, values, low_key, high_key) -> tuple[float, float]:
    low, high = layer.get(low_key), layer.get(high_key)
    low = float(np.min(values)) if low is None else float(low)
    high = float(np.max(values)) if high is None else float(high)
    if high <= low:
        if layer.get(low_key) is not None and layer.get(high_key) is not None:
            raise ValueError("The lower end of a range must be below the upper end.")
        high = low + 1.0
    return low, high


def _fit(fig, layer, x, y, sd, name, known: bool = True) -> None:
    """Line or Gaussian fit with a box of results."""
    kind = layer.get("fit", "None")
    if kind in (None, "None"):
        return
    low = layer.get("fit_low")
    high = layer.get("fit_high")
    use = np.isfinite(y) & np.isfinite(sd) & (sd > 0)
    use &= (x >= (-np.inf if low is None else low)) & (x <= (np.inf if high is None else high))
    if use.sum() < (3 if kind == "Line" else 5):
        raise ValueError("The fit range holds too few points.")
    x, y, sd = x[use], y[use], sd[use]
    dense = np.linspace(x.min(), x.max(), 400)
    if kind == "Line":
        line = fit_line(x, y, sd)
        # Without error bars the scatter about the line sets the errors.
        scale = 1.0 if known else np.sqrt(line.chi2 / max(line.dof, 1))
        curve = line.at(dense)
        rows = [("a", line.intercept, line.intercept_sd * scale),
                ("b", line.slope, line.slope_sd * scale)]
        formula, chi2, dof = "y = a + b x", line.chi2, line.dof
    else:
        floor = float(np.percentile(y, 10))
        half = x[y > floor + 0.5 * (y.max() - floor)]
        start = [floor, float(y.max()) - floor, float(x[np.argmax(y)]),
                 max(float(np.ptp(half)) * 0.6, np.ptp(x) / 50)]
        try:
            best, cov = curve_fit(gaussian, x, y, p0=start, sigma=sd, absolute_sigma=known,
                                  maxfev=8000)
        except RuntimeError as error:
            raise ValueError("The Gaussian fit did not converge. Try another range.") from error
        curve, error = gaussian(dense, *best), np.sqrt(np.diag(cov))
        rows = list(zip(("y<sub>0</sub>", "A", "x<sub>0</sub>", "w"), [*best[:3], abs(best[3])],
                        error, strict=True))
        chi2, dof = float((((y - gaussian(x, *best)) / sd) ** 2).sum()), len(x) - 4
        formula = "y = y<sub>0</sub> + A e<sup>−((x−x₀)/w)²</sup>"
    fig.add_scatter(x=dense, y=curve, mode="lines", name=f"{kind} fit",
                    line={"color": F.INK, "width": 2.2})
    text = [f"<b>Curve fit results</b><br>{formula}"]
    text += [f"{word} = {F._pm(float(v), float(e))}" for word, v, e in rows]
    if known:
        text.append(f"χ² = {chi2:.2f} for {dof} degrees of freedom")
    count = sum(1 for a in fig.layout.annotations if "Curve fit" in (a.text or ""))
    F._box(fig, "<br>".join(text), 0.015, 0.975 - 0.3 * count, "left")


def copy_recipe(recipe: dict) -> dict:
    return copy.deepcopy(recipe)
