"""All figures. One frame style, with a box, minor ticks and black text."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .calibration import AmFit
from .counting import Count, Gates, Peak, spectrum
from .extraction import gaussian, spec_maximum, trapezoid_measure
from .lifetime import Lifetime, Line
from .settings import GAUSS, METHOD_NAMES, SAMPLES, SPEC, TRAP, Settings
from .units import EnergyUnit, TimeUnit

INK = "#111111"
BLUE = "#1239b5"
RED = "#d7191c"
BROWN = "#7a3410"
GREEN = "#008a5e"
PINK = "#e3126e"
GRAY = "#6b6b6b"
SIGNAL_FILL = "rgba(255,120,170,0.24)"
BACKGROUND_FILL = "rgba(90,210,120,0.22)"
BAND_COLORS = ("#1239b5", "#d95f02", "#008a5e", "#8e3bb0", "#8c6d1f", "#4b4b4b")
METHOD_COLORS = {SPEC: BLUE, GAUSS: RED, TRAP: GREEN}
METHOD_SYMBOLS = {SPEC: "circle", GAUSS: "square", TRAP: "diamond"}
METHOD_DASHES = {SPEC: "solid", GAUSS: "dash", TRAP: "dot"}
FONT = "Helvetica, Arial, sans-serif"
# Fixed to the lower edge of the figure, so two rows never touch the axis title.
BOTTOM_LEGEND = {"orientation": "h", "x": 0.5, "xanchor": "center", "yref": "container",
                 "y": 0.012, "yanchor": "bottom"}
HEAT = [
    [0.0, "rgba(255,255,255,0)"],
    [0.0001, "#ffc9c0"],
    [0.15, "#ff5a45"],
    [0.35, "#e01212"],
    [0.6, "#8d0606"],
    [1.0, "#120000"],
]


# --- Frame ------------------------------------------------------------------


POWER_TICKS = 1.25


def _axis(**extra):
    return {
        "showline": True,
        "linecolor": INK,
        "linewidth": 1.4,
        "mirror": "ticks",
        "ticks": "outside",
        "ticklen": 7,
        "tickwidth": 1.3,
        "tickcolor": INK,
        "minor": {"ticks": "outside", "ticklen": 4, "tickwidth": 1, "tickcolor": INK},
        "showgrid": False,
        "zeroline": False,
        "title": {"standoff": 12},
        **extra,
    }


def _finish(fig: go.Figure, title: str, subtitle: str = "", height: int = 500, **layout):
    text = f"<b>{title}</b>"
    if subtitle:
        text += f"<br><span style='font-size:13px;color:{GRAY}'>{subtitle}</span>"
    fig.update_layout(
        title={"text": text, "x": 0.5, "xanchor": "center", "y": 1 - 16 / height,
               "yanchor": "top", "font": {"size": 18}},
        font={"family": FONT, "size": 14, "color": INK},
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=height,
        margin={"l": 84, "r": 34, "t": 84, "b": 68},
        legend={
            "bgcolor": "rgba(255,255,255,0.9)",
            "bordercolor": INK,
            "borderwidth": 1,
            "x": 0.985,
            "xanchor": "right",
            "y": 0.975,
            "yanchor": "top",
            "font": {"size": 12.5},
        },
        hoverlabel={"font": {"family": FONT, "size": 13}},
    )
    fig.update_layout(**layout)
    # Plotly draws powers of ten a quarter larger than the other numbers.
    fig.for_each_xaxis(_even_ticks)
    fig.for_each_yaxis(_even_ticks)
    return fig


def _even_ticks(axis) -> None:
    if axis.type == "log" and axis.exponentformat == "power":
        axis.tickfont.size = 14 / POWER_TICKS


def _box(fig, text, x=0.985, y=0.975, xanchor="right", yanchor="top", size=12.5, **where):
    """A boxed note such as the results of a curve fit."""
    fig.add_annotation(
        text=text, x=x, y=y, xanchor=xanchor, yanchor=yanchor, showarrow=False, align="left",
        bgcolor="rgba(255,255,255,0.93)", bordercolor=INK, borderwidth=1, borderpad=6,
        font={"size": size, "color": INK},
        **({"xref": "paper", "yref": "paper"} | where),
    )


def _legend_left(fig):
    fig.update_layout(legend={"x": 0.015, "xanchor": "left"})


def _steps(edges, counts, floor=None):
    """Corner points that draw a histogram as one line."""
    counts = np.asarray(counts, dtype=float)
    if floor is not None:
        counts = np.maximum(counts, floor)
    return np.repeat(edges, 2)[1:-1], np.repeat(counts, 2)


def _log_range(top: float) -> list[float]:
    return [np.log10(0.7), np.log10(max(top, 10) * 6)]


def _exponent(value: float) -> str:
    """Value for a log axis title or a fit box, such as 1.65 × 10⁻⁴."""
    if not np.isfinite(value) or value == 0:
        return f"{value:g}"
    power = int(np.floor(np.log10(abs(value))))
    if -3 < power < 5:
        return f"{value:.4g}"
    return f"{value / 10.0**power:.3f} × 10<sup>{power}</sup>".replace("-", "−")


def _pm(value: float, error: float) -> str:
    """Value and error with the digits that the error allows."""
    if not (np.isfinite(value) and np.isfinite(error)) or error <= 0:
        return f"{value:.4g}"
    power = int(np.floor(np.log10(max(abs(value), error))))
    unit = 10.0**power if not -3 < power < 5 else 1.0
    digits = max(0, 1 - int(np.floor(np.log10(error / unit))))
    text = f"{value / unit:.{digits}f} ± {error / unit:.{digits}f}"
    if unit != 1.0:
        text = f"({text}) × 10<sup>{power}</sup>"
    return text.replace("-", "−")


def p_value(chi2: float, dof: int) -> float:
    from scipy.stats import chi2 as distribution

    return float(distribution.sf(chi2, dof)) if dof > 0 else np.nan


# --- Waveforms --------------------------------------------------------------


def spec_waveform(
    y: np.ndarray, event: dict, method: str, settings: Settings, time: TimeUnit,
    energy: EnergyUnit, name: str,
) -> go.Figure:
    """Spec amp waveform with the maximum, the average and the Gaussian fit."""
    x = time.show(np.arange(SAMPLES))
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines", line={"color": BLUE, "width": 1.6},
                    name="Spec amp waveform")
    base, height, peak = event["spec_baseline"], event["spec_energy"], event["spec_time"]
    t = time.show(peak)
    fig.add_scatter(x=[x[0], x[-1]], y=[base, base], mode="lines",
                    line={"color": INK, "width": 1.2, "dash": "dash"},
                    name="Average without the peak")
    fig.add_scatter(x=[t], y=[base + height], mode="markers",
                    marker={"symbol": "circle", "size": 11, "color": "white",
                            "line": {"color": BLUE, "width": 2.4}},
                    name="Maximum")
    lines = [
        "<b>Spec amp maximum</b>",
        f"Energy = {energy.text(height)}",
        f"Time = {time.text(peak)}",
    ]
    if np.isfinite(event["gauss_energy"]):
        fitted = gaussian(np.arange(SAMPLES), event["gauss_baseline"], event["gauss_energy"],
                          event["gauss_time"], event["gauss_width"])
        fig.add_scatter(x=x, y=fitted, mode="lines", line={"color": RED, "width": 2},
                        name="Gaussian fit")
        lines += [
            "",
            "<b>Gaussian fit</b> &nbsp;y = y<sub>0</sub> + A e<sup>−((x−x₀)/w)²</sup>",
            f"y<sub>0</sub> = {event['gauss_baseline']:.0f}".replace("-", "−"),
            f"A = {event['gauss_energy']:.0f} ± {event['gauss_energy_sd']:.0f} a.u.",
            f"x<sub>0</sub> = {time.show(event['gauss_time']):.2f}"
            f" ± {event['gauss_time_sd'] * time.step:.2f} {time.short}",
            f"w = {event['gauss_width'] * time.step:.2f} {time.short}",
        ]
    else:
        lines += ["", "<b>Gaussian fit</b> did not converge"]
    late = peak > 0.55 * SAMPLES
    arrow = time.show(peak + (230 if late else -230))
    fig.add_annotation(x=arrow, y=base + height, ax=arrow, ay=base, axref="x", ayref="y",
                       showarrow=True, arrowhead=2, startarrowhead=2, arrowside="end+start",
                       arrowwidth=1.3, arrowcolor=INK, text="")
    fig.add_scatter(x=[t, arrow], y=[base + height] * 2, mode="lines", showlegend=False,
                    line={"color": INK, "width": 1, "dash": "dot"}, hoverinfo="skip")
    fig.add_annotation(x=arrow, y=base + 0.5 * height, text="Proton energy", textangle=-90,
                       xshift=13 if late else -13, showarrow=False)
    fig.update_xaxes(**_axis(title={"text": time.label}, range=[x[0], x[-1]]))
    low, high = float(np.min(y)), float(max(np.max(y), base + height))
    room = high - low
    fig.update_yaxes(**_axis(title={"text": "Pulse height (arbitrary unit)"}, tickformat=",d",
                             range=[low - 0.08 * room, high + 0.42 * room]))
    _box(fig, "<br>".join(lines), *((0.015, 0.975, "left") if late else (0.985, 0.975)))
    _finish(fig, "Spec amp waveform", name, 540,
            legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 152, "l": 96})
    return fig


def preamp_waveform(
    y: np.ndarray, event: dict, method: str, settings: Settings, time: TimeUnit,
    energy: EnergyUnit, name: str,
) -> go.Figure:
    """Preamp waveform with both trapezoids and the points read from them."""
    result, curves = trapezoid_measure(y, settings.trap)
    r = {key: value[0] for key, value in result.items()}
    x = time.show(np.arange(SAMPLES))
    fig = go.Figure()
    fig.add_scatter(x=x, y=curves.signal[0], mode="lines", name="Preamp waveform",
                    line={"color": "#c79a7c", "width": 1})
    fig.add_scatter(x=x, y=curves.time[0], mode="lines", name="Time filter",
                    line={"color": BLUE, "width": 2, "dash": "dot"})
    fig.add_scatter(x=x, y=curves.energy[0], mode="lines", name="Energy filter",
                    line={"color": INK, "width": 2.6})
    level = settings.trap.crossing * r["maximum"]
    if r["ok"]:
        fig.add_scatter(x=time.show(np.array([r["first"], r["last"]])), y=[level, level],
                        mode="lines+markers", name=f"{100 * settings.trap.crossing:g} % crossings",
                        line={"color": GRAY, "width": 1.2, "dash": "dash"},
                        marker={"symbol": "triangle-up", "size": 10, "color": GRAY})
    fig.add_scatter(x=[time.show(r["middle"])], y=[r["energy"]], mode="markers", name="Energy",
                    marker={"symbol": "circle", "size": 12, "color": "white",
                            "line": {"color": RED, "width": 2.6}})
    fig.add_vline(x=time.show(r["time"]), line={"color": GREEN, "width": 1.8, "dash": "dash"})
    fig.add_annotation(x=time.show(r["time"]), y=0.03, yref="paper", text="Proton time",
                       textangle=-90, xshift=-11, yanchor="bottom", showarrow=False,
                       font={"color": GREEN}, bgcolor="rgba(255,255,255,0.85)")
    late = r["time"] > 0.5 * SAMPLES
    note = [
        "<b>Trapezoid filter</b>",
        f"Energy = {energy.text(r['energy'])}",
        f"Time = {time.text(r['time'])}",
        f"Rise {settings.trap.energy_rise}, top {settings.trap.energy_top}, "
        f"decay {settings.trap.decay:g} samples",
    ]
    if not r["ok"]:
        note.append("The trapezoid is cut by the end of the record.")
    _box(fig, "<br>".join(note), *((0.015, 0.975, "left") if late else (0.985, 0.975)))
    low, high = np.percentile(curves.signal[0], [0.05, 99.95])
    high = max(high, r["maximum"])
    fig.update_xaxes(**_axis(title={"text": time.label}, range=[x[0], x[-1]]))
    fig.update_yaxes(**_axis(title={"text": "Pulse height (arbitrary unit)"}, tickformat=",d",
                             range=[low - 0.1 * (high - low), high + 0.32 * (high - low)]))
    _finish(fig, "Preamp waveform and trapezoid filters", name, 540,
            legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 152, "l": 96})
    return fig


# --- Spectra ----------------------------------------------------------------


def _windows(fig, gates: Gates, time: TimeUnit, vertical=True, labels=True):
    parts = (
        ("signal", gates.signal, SIGNAL_FILL, "R-II<br>signal"),
        ("background", gates.background, BACKGROUND_FILL, "R-III<br>background"),
    )
    for _, (low, high), color, text in parts:
        a, b = time.show(low), time.show(high)
        if vertical:
            fig.add_vrect(x0=a, x1=b, fillcolor=color, layer="below",
                          line={"color": INK, "width": 1, "dash": "dot"})
            if labels:
                fig.add_annotation(x=(a + b) / 2, y=0.985, yref="paper", yanchor="top",
                                   text=text, showarrow=False, font={"size": 12})
        else:
            fig.add_hrect(y0=a, y1=b, fillcolor=color, layer="below",
                          line={"color": INK, "width": 1, "dash": "dot"})


def timing_spectrum(
    marks: pd.DataFrame, gates: Gates, time: TimeUnit, method: str, name: str,
    width: int = 4, log: bool = True,
) -> go.Figure:
    """Arrival time spectrum with the signal and background windows."""
    edges = np.arange(0, SAMPLES + width, width, dtype=float)
    chosen = marks[marks["timing"]]
    counts, _ = np.histogram(chosen["time"], edges)
    x, y = _steps(time.show(edges), counts, 0.1 if log else None)
    fig = go.Figure()
    _windows(fig, gates, time)
    color = METHOD_COLORS[method]
    fig.add_scatter(x=x, y=y, mode="lines", name=METHOD_NAMES[method], fill="tozeroy",
                    line={"color": color, "width": 1.3}, fillcolor=_fade(color, 0.35),
                    hovertemplate="%{x:.2f}: %{y:.0f} counts<extra></extra>")
    top = max(counts.max(initial=0), 1)
    fig.update_xaxes(**_axis(title={"text": time.label},
                             range=[time.show(0), time.show(SAMPLES)]))
    fig.update_yaxes(**_axis(title={"text": f"Counts per {width * time.sample_us:g} µs"},
                             **({"type": "log", "range": [np.log10(0.7), np.log10(top * 12)],
                                 "dtick": 1, "exponentformat": "power"}
                                if log else {"range": [0, top * 1.22]})))
    _finish(fig, "Proton arrival time spectrum", f"{name}, {METHOD_NAMES[method]}", 480)
    fig.update_layout(showlegend=True, legend_y=0.87)  # below the names of the windows
    return fig


def _fade(color: str, alpha: float) -> str:
    r, g, b = (int(color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def _peak_labels(fig, peak: Peak | None, energy: EnergyUnit, heights, log=True, limit=np.inf):
    """Write the number of protons above each peak."""
    if peak is None:
        return
    words = ("1 proton", "2 protons", "3 protons", "4 protons")
    for k, word in enumerate(words, start=1):
        x = energy.show(k * peak.center)
        height = heights(k * peak.center, peak.sigma * np.sqrt(k))
        if x > limit or height < (1 if k == 1 else 4):
            continue
        fig.add_annotation(x=x, y=np.log10(height) if log else height, text=word, showarrow=True,
                           arrowhead=2, arrowsize=0.9, arrowwidth=1.2, ax=0 if k == 1 else 22,
                           ay=-34, font={"size": 13})


def energy_bins(energy: EnergyUnit, width: float, top: float) -> np.ndarray:
    return np.arange(0, top + width, width)


def energy_spectrum(
    marks: pd.DataFrame, gates: Gates, energy: EnergyUnit, method: str, name: str,
    width: float, top: float, peak: Peak | None = None, log: bool = True,
) -> go.Figure:
    """Energy spectrum of every event in the file."""
    edges = energy_bins(energy, width, top)
    values = energy.show(marks.loc[marks["passed"], "energy"].to_numpy())
    counts, _ = np.histogram(values, edges)
    x, y = _steps(edges, counts, 0.1 if log else None)
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines", name="All events", fill="tozeroy",
                    line={"color": PINK, "width": 1.5}, fillcolor=_fade(PINK, 0.18),
                    hovertemplate="%{x:.2f}: %{y:.0f} counts<extra></extra>")

    def height(center, half):
        near = (edges[:-1] > energy.show(center - half)) & (edges[1:] < energy.show(center + half))
        return counts[near].max(initial=0)

    _peak_labels(fig, peak, energy, height, log, top)
    high = max(counts.max(initial=0), 1)
    fig.update_xaxes(**_axis(title={"text": energy.label}, range=[0, top]))
    fig.update_yaxes(**_axis(title={"text": f"Counts per {width:g} {energy.short}"},
                             **({"type": "log", "range": _log_range(high), "dtick": 1,
                                 "exponentformat": "power"} if log else {"range": [0, 1.2 * high]})
                             ))
    return _finish(fig, "Proton energy spectrum", f"{name}, {METHOD_NAMES[method]}", 480,
                   showlegend=True)


def net_spectrum(
    marks: pd.DataFrame, gates: Gates, energy: EnergyUnit, method: str, name: str,
    width: float, top: float, log: bool = True,
) -> go.Figure:
    """Signal, scaled background and net spectrum with the counting bands."""
    edges = energy_bins(energy, width, top)
    table = spectrum(marks, gates, edges, energy.scale)
    floor = 0.1 if log else None
    fig = go.Figure()
    high = max(float(table["signal"].max()), 1.0)
    for number, (low, up) in enumerate(gates.bands):
        a, b = energy.show(low), min(energy.show(up), top)
        if a >= top:
            break
        color = BAND_COLORS[number % len(BAND_COLORS)]
        fig.add_vrect(x0=a, x1=b, fillcolor=_fade(color, 0.09), layer="below",
                      line={"color": INK, "width": 1, "dash": "dot"})
        fig.add_annotation(x=(a + b) / 2, y=0.985, yref="paper", yanchor="top", showarrow=False,
                           text=f"<b>{number + 1}</b><br>proton{'s' if number else ''}",
                           font={"color": color, "size": 13})
    for column, label, color, dash, thick in (
        ("signal", "Signal window", GREEN, "solid", 1.6),
        ("scaled_background", "Background, scaled", INK, "solid", 1.3),
        ("net", "Background subtracted", RED, "dot", 2.0),
    ):
        x, y = _steps(edges, table[column], floor)
        fig.add_scatter(x=x, y=y, mode="lines", name=label,
                        line={"color": color, "width": thick, "dash": dash},
                        hovertemplate="%{x:.2f}: %{y:.1f}<extra>" + label + "</extra>")
    fig.update_xaxes(**_axis(title={"text": energy.label}, range=[0, top]))
    fig.update_yaxes(**_axis(title={"text": f"Counts per {width:g} {energy.short}"},
                             **({"type": "log", "range": [np.log10(0.7), np.log10(high * 14)],
                                 "dtick": 1, "exponentformat": "power"}
                                if log else {"range": [min(0, float(table['net'].min()) * 1.2),
                                                       1.3 * high]})))
    return _finish(fig, "Counting protons in the energy spectrum",
                   f"{name}, {METHOD_NAMES[method]}", 520,
                   legend={"y": 0.80})


COLOR_MAPS = {
    "Red, as in my dissertation": HEAT,
    "Rainbow": "Turbo",
    "Blue to yellow": "Viridis",
    "Black to yellow": "Inferno",
    "Gray": "Greys",
}


def _count_ticks(high: float, gap: float = 0.045) -> list[int]:
    """Whole numbers for a square root color scale, far enough apart to read."""
    ticks: list[int] = []
    for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000):
        last = np.sqrt(ticks[-1]) if ticks else -np.inf
        if v <= high and np.sqrt(v) - last > gap * np.sqrt(high):
            ticks.append(v)
    return ticks


def _density(counts, x, y, colors, text: str, bar: dict | None = None) -> go.Heatmap:
    """Heat map with a square root scale, so single events stay visible."""
    high = float(np.max(counts, initial=1))
    ticks = _count_ticks(high)
    return go.Heatmap(
        x=x, y=y, z=np.where(counts > 0, np.sqrt(counts), np.nan), customdata=counts,
        colorscale=colors, zmin=0, zmax=np.sqrt(high),
        colorbar={"title": {"text": "Counts", "side": "right"}, "outlinecolor": INK,
                  "outlinewidth": 1, "ticks": "outside", "tickvals": np.sqrt(ticks),
                  "ticktext": [str(v) for v in ticks], "thickness": 16, **(bar or {})},
        hovertemplate=text + ": %{customdata:.0f} counts<extra></extra>",
    )


def energy_time_map(
    marks: pd.DataFrame, gates: Gates, time: TimeUnit, energy: EnergyUnit, method: str,
    name: str, energy_width: float, top: float, time_width: int = 8,
    peak: Peak | None = None, notes: bool = True, colors="Red, as in my dissertation",
    sides: bool = True,
) -> go.Figure:
    """Energy against arrival time, with or without the two spectra along the sides."""
    chosen = marks[marks["passed"]]
    ex = energy_bins(energy, energy_width, top)
    ey = np.arange(0, SAMPLES + time_width, time_width, dtype=float)
    kev = energy.show(chosen["energy"].to_numpy())
    counts, _, _ = np.histogram2d(chosen["time"], kev, bins=(ey, ex))
    # The map is the lower left of four fields, or the only one.
    if sides:
        fig = make_subplots(
            rows=2, cols=2, shared_xaxes=True, shared_yaxes=True, column_widths=[0.80, 0.20],
            row_heights=[0.24, 0.76], horizontal_spacing=0.038, vertical_spacing=0.03)
        here, xref, yref = {"row": 2, "col": 1}, "x3", "y3"
    else:
        fig, here, xref, yref = go.Figure(), {}, "x", "y"
    fig.add_trace(
        _density(counts, (ex[1:] + ex[:-1]) / 2, time.show((ey[1:] + ey[:-1]) / 2),
                 COLOR_MAPS.get(colors, colors),
                 f"%{{x:.2f}} {energy.short}, %{{y:.1f}} {time.short}",
                 {"x": 1.015, "len": 0.76 if sides else 1.0, "y": 0.0, "yanchor": "bottom"}),
        **here)
    if sides:
        x, y = _steps(ex, counts.sum(axis=0), 0.1)
        fig.add_scatter(x=x, y=y, mode="lines", fill="tozeroy", showlegend=False, row=1, col=1,
                        line={"color": PINK, "width": 1.2}, fillcolor=_fade(PINK, 0.25),
                        hovertemplate="%{x:.2f}: %{y:.0f} counts<extra></extra>")
        y, x = _steps(time.show(ey), counts.sum(axis=1), 0.1)
        fig.add_scatter(x=x, y=y, mode="lines", fill="tozerox", showlegend=False, row=2, col=2,
                        line={"color": BLUE, "width": 1.2}, fillcolor=_fade(BLUE, 0.25),
                        hovertemplate="%{y:.1f}: %{x:.0f} counts<extra></extra>")
    for (low, high), color in ((gates.signal, SIGNAL_FILL), (gates.background, BACKGROUND_FILL)):
        for place in ({"row": 2, "col": 1}, {"row": 2, "col": 2}) if sides else ({},):
            fig.add_hrect(y0=time.show(low), y1=time.show(high), fillcolor=color, layer="below",
                          line={"color": INK, "width": 0.9, "dash": "dot"}, **place)
    fig.update_xaxes(**_axis(), **here)
    fig.update_yaxes(**_axis(), **here)
    fig.update_xaxes(title_text=energy.label, range=[0, top], **here)
    fig.update_yaxes(title_text=time.label, range=[time.show(0), time.show(SAMPLES)], **here)
    if sides:
        fig.update_xaxes(**_axis(range=[0, top]), row=1, col=1)
        fig.update_yaxes(**_axis(range=[time.show(0), time.show(SAMPLES)]), row=2, col=2)
        fig.update_xaxes(showticklabels=False, row=1, col=1)
        fig.update_yaxes(showticklabels=False, row=2, col=2)
        for axis, side in ((counts.sum(axis=0), "y"), (counts.sum(axis=1), "x")):
            style = _axis(type="log", dtick=1, exponentformat="power",
                          range=[np.log10(0.7), np.log10(max(axis.max(initial=1), 10) * 3)],
                          title={"text": "Counts"})
            if side == "y":
                fig.update_yaxes(**style, row=1, col=1)
            else:
                fig.update_xaxes(**{**style, "dtick": 2}, tickangle=0, row=2, col=2)
    for (low, high_edge), text in (
        (gates.signal, "Proton counting window"), (gates.background, "Background window"),
    ):
        fig.add_annotation(x=0.985, xref=f"{xref} domain", xanchor="right", showarrow=False,
                           y=time.show(0.5 * (low + high_edge)), yref=yref, text=text)
    if peak is not None:
        low = time.show(gates.signal[0])
        words = ("1 proton", "2 protons", "3 protons")
        close = 2 * peak.center * energy.scale < 0.17 * top  # labels would touch
        for k, word in enumerate(words, start=1):
            x = energy.show(k * peak.center)
            if x < 0.97 * top:
                fig.add_annotation(x=x, y=low, xref=xref, yref=yref, text=word, showarrow=True,
                                   arrowhead=2, ax=0, ay=12 + 19 * k if close else 34,
                                   arrowwidth=1.2)
        if notes:
            for part, sample, text in (
                (1.05, gates.background[1] + 260, "Decays in flight"),
                (0.33, gates.background[1] + 480, "Low energy noise"),
            ):
                fig.add_annotation(
                    x=energy.show(peak.center * part), y=time.show(sample), xref=xref, yref=yref,
                    ax=energy.show(peak.center * 1.05) + 0.09 * top, axref=xref,
                    ay=time.show(sample), ayref=yref, text=text, showarrow=True, arrowhead=2,
                    xanchor="left", arrowwidth=1.2)
    return _finish(fig, "Arrival time against energy", f"{name}, {METHOD_NAMES[method]}", 700,
                   showlegend=False, margin={"r": 96})


def energy_time_surface(
    marks: pd.DataFrame, gates: Gates, time: TimeUnit, energy: EnergyUnit, method: str,
    name: str, energy_width: float, top: float, time_width: int = 10,
) -> go.Figure:
    """The energy and time histogram as a surface, on a log scale."""
    chosen = marks[marks["passed"]]
    ex = energy_bins(energy, energy_width, top)
    ey = np.arange(gates.signal[0] - 60, gates.background[1] + time_width, time_width, dtype=float)
    counts, _, _ = np.histogram2d(chosen["time"], energy.show(chosen["energy"].to_numpy()),
                                  bins=(ey, ex))
    height = np.log10(counts + 1)
    ticks = [v for v in (0, 1, 3, 10, 30, 100, 300, 1000, 3000) if v <= max(counts.max(), 1)]
    fig = go.Figure(go.Surface(
        x=(ex[1:] + ex[:-1]) / 2, y=time.show((ey[1:] + ey[:-1]) / 2), z=height,
        customdata=counts, colorscale="Turbo",
        colorbar={"title": {"text": "Counts", "side": "right"}, "thickness": 18, "len": 0.7,
                  "tickvals": np.log10(np.array(ticks) + 1), "ticktext": [str(v) for v in ticks],
                  "outlinecolor": INK, "outlinewidth": 1},
        lighting={"ambient": 0.65, "diffuse": 0.7, "specular": 0.15},
        hovertemplate=f"%{{x:.1f}} {energy.short}, %{{y:.1f}} {time.short}: "
                      "%{customdata:.0f} counts<extra></extra>",
    ))
    wall = {"showbackground": True, "backgroundcolor": "#f5f6f8", "gridcolor": "#c9cdd3",
            "linecolor": INK, "ticks": "outside", "tickcolor": INK}
    fig.update_layout(scene={
        "xaxis": {"title": {"text": energy.label}, **wall},
        "yaxis": {"title": {"text": time.label}, **wall},
        "zaxis": {"title": {"text": "Counts"}, "tickvals": np.log10(np.array(ticks) + 1),
                  "ticktext": [str(v) for v in ticks], **wall},
        "camera": {"eye": {"x": -1.35, "y": -1.55, "z": 0.95}, "center": {"z": -0.12}},
        "aspectratio": {"x": 1.35, "y": 1.1, "z": 0.72},
    })
    return _finish(fig, "Protons in energy and arrival time",
                   f"{name}, {METHOD_NAMES[method]}", 640,
                   margin={"l": 10, "r": 10, "t": 70, "b": 10})


def spectra_by_length(
    items: list[tuple[str, np.ndarray, np.ndarray]], label: str, limit: tuple[float, float],
    title: str, method: str,
) -> go.Figure:
    """One spectrum per series, shifted upward so all of them can be seen."""
    fig = go.Figure()
    high = max((float(np.max(c)) for _, _, c in items), default=1.0) or 1.0
    step = 0.42 * high
    colors = _ramp(len(items))
    for i in reversed(range(len(items))):
        name, edges, counts = items[i]
        x, y = _steps(edges, counts)
        base = i * step
        fig.add_scatter(x=x, y=np.full_like(x, base), mode="lines", showlegend=False,
                        line={"width": 0.6, "color": GRAY}, hoverinfo="skip")
        fig.add_scatter(x=x, y=y + base, mode="lines", fill="tonexty", name=name,
                        line={"color": colors[i], "width": 1.6}, fillcolor=_fade(colors[i], 0.72),
                        customdata=y, hovertemplate="%{customdata:.1f}<extra>" + name + "</extra>")
        fig.add_annotation(x=0.985, xref="paper", xanchor="right", y=base, yshift=11, text=name,
                           showarrow=False, font={"color": colors[i], "size": 14})
    fig.update_xaxes(**_axis(title={"text": label}, range=list(limit)))
    fig.update_yaxes(**_axis(title={"text": "Counts per 10⁵ α + t, shifted for each series"},
                             range=[-0.15 * step, (len(items) - 1) * step + 1.12 * high],
                             showticklabels=False, ticks="", mirror=True,
                             minor={"ticks": ""}))
    return _finish(fig, title, f"All series, {METHOD_NAMES[method]}", 560,
                   showlegend=False)


def _ramp(count: int) -> list[str]:
    stops = np.array([[18, 57, 181], [0, 138, 160], [0, 138, 94], [214, 150, 0], [215, 25, 28]])
    where = np.linspace(0, len(stops) - 1, max(count, 1))
    colors = [
        [np.interp(w, range(len(stops)), stops[:, c]) for c in range(3)] for w in where
    ]
    return ["#" + "".join(f"{int(round(v)):02x}" for v in color) for color in colors]


def compare_spectra(
    results: dict[str, tuple[pd.DataFrame, Gates, Peak | None]], name: str
) -> go.Figure:
    """Net spectra of the three methods on a common energy scale."""
    fig = go.Figure()
    edges = np.arange(0, 4.5, 0.04)
    high = 1.0
    for method, (marks, gates, peak) in results.items():
        if peak is None:
            continue
        table = spectrum(marks, gates, edges, 1 / peak.center)
        x, y = _steps(edges, table["net"], 0.1)
        high = max(high, float(table["net"].max()))
        fig.add_scatter(x=x, y=y, mode="lines",
                        name=f"{METHOD_NAMES[method]}, FWHM {100 * peak.fwhm / peak.center:.1f} %",
                        line={"color": METHOD_COLORS[method], "width": 2,
                              "dash": METHOD_DASHES[method]})
    fig.update_xaxes(**_axis(title={"text": "Energy / single-proton peak"}, range=[0, 4.4]))
    fig.update_yaxes(**_axis(title={"text": "Net counts per 0.04"}, type="log", dtick=1,
                             exponentformat="power", range=_log_range(high)))
    return _finish(fig, "The three methods on one energy scale", name, 480)


def method_scatter(
    events: pd.DataFrame, x_method: str, y_method: str, what: str, unit: TimeUnit | EnergyUnit,
    y_unit: TimeUnit | EnergyUnit, name: str, top: float,
) -> go.Figure:
    """Event by event comparison of two methods."""
    a = unit.show(events[f"{x_method}_{what}"].to_numpy())
    b = y_unit.show(events[f"{y_method}_{what}"].to_numpy())
    good = np.isfinite(a) & np.isfinite(b)
    if what == "energy":
        edges = np.linspace(0, top, 141)
        label = "Energy"
    else:
        edges = np.linspace(unit.show(0), unit.show(SAMPLES), 171)
        label = "Time"
    counts, _, _ = np.histogram2d(b[good], a[good], bins=(edges, edges))
    middle = (edges[1:] + edges[:-1]) / 2
    fig = go.Figure()
    fig.add_scatter(x=[edges[0], edges[-1]], y=[edges[0], edges[-1]], mode="lines",
                    line={"color": GRAY, "width": 1.2, "dash": "dash"}, name="Equal values")
    fig.add_heatmap(x=middle, y=middle, z=np.where(counts > 0, np.log10(counts + 1), np.nan),
                    customdata=counts, colorscale=HEAT, zmin=0, showscale=False,
                    hovertemplate="%{x:.1f}, %{y:.1f}: %{customdata:.0f} counts<extra></extra>")
    fig.update_xaxes(**_axis(title={"text": f"{label}, {METHOD_NAMES[x_method]} ({unit.short})"},
                             range=[edges[0], edges[-1]]))
    fig.update_yaxes(**_axis(title={"text": f"{label}, {METHOD_NAMES[y_method]} ({y_unit.short})"},
                             range=[edges[0], edges[-1]]))
    fig = _finish(fig, f"{label} from two methods", name, 480, showlegend=True)
    _legend_left(fig)
    return fig


# --- Counting ---------------------------------------------------------------


def multiplicity(count: Count, method: str, name: str) -> go.Figure:
    """Openings with one, two, three protons next to the Poisson expectation."""
    from math import factorial

    total, bands = count.total, count.bands
    openings = total["openings"]
    mean = total["poisson"] / openings
    k = bands["protons"].to_numpy()
    expected = np.array([openings * np.exp(-mean) * mean**n / factorial(int(n)) for n in k])
    color = METHOD_COLORS[method]
    fig = go.Figure()
    fig.add_bar(x=k, y=np.maximum(bands["net"], 0.01), name="Counted, background subtracted",
                width=0.55, marker={"color": _fade(color, 0.35), "line": {"color": color,
                                                                           "width": 1.6}},
                error_y={"type": "data", "array": bands["net_sd"], "color": INK,
                         "thickness": 1.5, "width": 6})
    seen = expected > 0.1
    fig.add_scatter(x=k[seen], y=expected[seen], mode="markers", name="Poisson expectation",
                    marker={"symbol": "diamond", "size": 13, "color": "white",
                            "line": {"color": RED, "width": 2.4}})
    high = float(max(bands["net"].max(), expected.max(), 10))
    fig.update_xaxes(**_axis(title={"text": "Protons in one trap opening"}, tickvals=k,
                             range=[0.4, k.max() + 0.6], minor={"ticks": ""}))
    fig.update_yaxes(**_axis(title={"text": "Trap openings"}, type="log", dtick=1,
                             exponentformat="power", range=[-1, np.log10(high * 8)]))
    return _finish(fig, "Several protons in one opening", f"{name}, {METHOD_NAMES[method]}", 440)


def run_plot(
    runs, values, errors, mean, mean_sd, chi2, dof, label: str, title: str, subtitle: str,
    method: str | None = None,
) -> go.Figure:
    """Values run by run with the weighted mean."""
    color = METHOD_COLORS.get(method, BROWN)
    size, thick, cap = _marks_for(len(runs))
    fig = go.Figure()
    fig.add_scatter(x=runs, y=values, mode="markers", name="Run",
                    marker={"symbol": METHOD_SYMBOLS.get(method, "circle"),
                            "size": size + 2, "color": color},
                    error_y={"type": "data", "array": errors, "color": color, "thickness": thick,
                             "width": cap})
    if np.isfinite(mean):
        fig.add_hline(y=mean, line={"color": INK, "width": 1.6})
        fig.add_hrect(y0=mean - mean_sd, y1=mean + mean_sd, fillcolor="rgba(0,0,0,0.10)",
                      line_width=0, layer="below")
        note = f"Weighted mean = {_pm(mean, mean_sd)}"
        if dof > 0:
            note += f"<br>χ² = {chi2:.2f} for {dof} degrees of freedom"
        _box(fig, note, 0.015, 0.975, "left")
    v, e = np.asarray(values, float), np.nan_to_num(np.asarray(errors, float))
    if np.isfinite(v).any():
        low, high = np.nanmin(v - e), np.nanmax(v + e)
        room = (high - low) or abs(high) or 1
        fig.update_yaxes(range=[low - 0.25 * room, high + 0.6 * room])
    fig.update_xaxes(**_axis(title={"text": "Run number"}, tickformat="d"))
    fig.update_yaxes(**_axis(title={"text": label}))
    return _finish(fig, title, subtitle, 420, showlegend=True)


def compare_counts(table: pd.DataFrame, name: str) -> go.Figure:
    """Both proton counts for the three methods. The table holds the numbers."""
    fig = go.Figure()
    places = {m: i for i, m in enumerate(METHOD_NAMES)}
    for key, shift, label, symbol, color in (
        ("poisson", -0.12, "Timing spectrum, Poisson corrected", "circle", BLUE),
        ("direct", 0.12, "Direct count from the energy peaks", "square", RED),
    ):
        fig.add_scatter(x=[places[m] + shift for m in table["method"]], y=table[key],
                        mode="markers", name=label,
                        marker={"symbol": symbol, "size": 12, "color": color},
                        error_y={"type": "data", "array": table[f"{key}_sd"], "color": color,
                                 "thickness": 1.6, "width": 7})
    low = np.nanmin(table[["poisson", "direct"]].to_numpy()
                    - table[["poisson_sd", "direct_sd"]].to_numpy())
    high = np.nanmax(table[["poisson", "direct"]].to_numpy()
                     + table[["poisson_sd", "direct_sd"]].to_numpy())
    room = (high - low) or 1
    fig.update_xaxes(**_axis(title={"text": "Extraction method"}, tickvals=list(places.values()),
                             ticktext=[METHOD_NAMES[m] for m in places], range=[-0.6, 2.6],
                             minor={"ticks": ""}))
    fig.update_yaxes(**_axis(title={"text": "Protons"}, tickformat=",d", range=[low - 0.2 * room,
                                                               high + 0.75 * room]))
    return _finish(fig, "Protons counted with each method", name, 440)


# --- Neutron monitor --------------------------------------------------------


def _marks_for(count: int) -> tuple[float, float, float]:
    """Marker size, error bar thickness and cap width for this many runs."""
    if count <= 60:
        return 7, 1.3, 3
    return (5, 1.0, 2) if count <= 250 else (3.2, 0.7, 0)


def alpha_triton(table: pd.DataFrame, trends: dict[int, Line | None], name: str) -> go.Figure:
    """Alpha over triton counts against run number for the four detectors."""
    fig = make_subplots(rows=2, cols=2, horizontal_spacing=0.10, vertical_spacing=0.15,
                        subplot_titles=[f"Detector {d}" for d in (1, 2, 3, 4)])
    spread = np.nanmax(np.abs(table["ratio"] - 1) + table["ratio_sd"]) if len(table) else 0.05
    spread = 0.05 if not np.isfinite(spread) else max(1.75 * spread, 0.01)
    size, thick, cap = _marks_for(table["run"].nunique())
    named = set()
    for d in (1, 2, 3, 4):
        row, col = (d - 1) // 2 + 1, (d - 1) % 2 + 1
        part = table[table["detector"] == d]
        for flag, label, color, symbol in (
            (False, "Run", BROWN, "circle"),
            (True, "Run to look at", RED, "x"),
        ):
            rows = part[part["review"] == flag]
            if rows.empty:
                continue
            fig.add_scatter(x=rows["run"], y=rows["ratio"], mode="markers", row=row, col=col,
                            name=label, legendgroup=label, showlegend=label not in named,
                            marker={"color": color, "size": max(size, 7) if flag else size,
                                    "symbol": symbol},
                            error_y={"type": "data", "array": rows["ratio_sd"], "color": color,
                                     "thickness": thick, "width": cap})
            named.add(label)
        line = trends.get(d)
        if line is not None and len(part):
            x = np.array([part["run"].min(), part["run"].max()])
            fig.add_scatter(x=x, y=line.at(x), mode="lines", row=row, col=col, name="Line fit",
                            legendgroup="fit", showlegend="fit" not in named,
                            line={"color": INK, "width": 1.8})
            named.add("fit")
            number = "" if d == 1 else str(d)
            _box(fig, f"y = a + b x<br>a = {_pm(line.intercept, line.intercept_sd)}"
                      f"<br>b = {_pm(line.slope, line.slope_sd)}"
                      f"<br>χ² = {line.chi2:.1f} / {line.dof}", size=11, x=0.98, y=0.97,
                 xref=f"x{number} domain", yref=f"y{number} domain")
    fig.update_xaxes(**_axis(tickformat="d"))
    fig.update_yaxes(**_axis(range=[1 - spread, 1 + spread * 1.5]))
    for col in (1, 2):
        fig.update_xaxes(title_text="Run number", row=2, col=col)
    for row in (1, 2):
        fig.update_yaxes(title_text="Alpha count / triton count", row=row, col=1)
    _finish(fig, "Alpha to triton ratio of the neutron monitor", name, 720,
            legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 112, "t": 105})
    for note in fig.layout.annotations[:4]:
        note.yshift = 9
    return fig


def monitor_rates(table: pd.DataFrame, name: str) -> go.Figure:
    """Alpha + triton rate of each detector against run number."""
    fig = go.Figure()
    symbols = ("circle", "square", "diamond", "triangle-up")
    colors = (BLUE, RED, GREEN, "#d98200")
    size, thick, cap = _marks_for(table["run"].nunique())
    for d in (1, 2, 3, 4):
        part = table[table["detector"] == d]
        fig.add_scatter(x=part["run"], y=part["rate"], mode="markers", name=f"Detector {d}",
                        marker={"symbol": symbols[d - 1], "color": colors[d - 1], "size": size + 1},
                        error_y={"type": "data", "array": part["rate_sd"],
                                 "color": colors[d - 1], "thickness": thick, "width": cap})
    fig.update_xaxes(**_axis(title={"text": "Run number"}, tickformat="d"))
    fig.update_yaxes(**_axis(title={"text": "Alpha + triton rate (1/s)"}))
    _finish(fig, "Neutron monitor rate", name, 440,
            legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 112})
    return fig


# --- Calibration ------------------------------------------------------------


def am241(mv, counts, fit: AmFit | None, name: str) -> go.Figure:
    mv, counts = np.asarray(mv, float), np.asarray(counts, float)
    step = float(np.median(np.diff(mv))) if len(mv) > 1 else 1.0
    edges = np.append(mv - step / 2, mv[-1] + step / 2)
    x, y = _steps(edges, counts)
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines", name="Am-241", fill="tozeroy",
                    line={"color": RED, "width": 1.3}, fillcolor=_fade(RED, 0.18))
    if fit is not None:
        dense = np.linspace(fit.low, fit.high, 500)
        fig.add_scatter(x=dense, y=fit.curve(dense), mode="lines", name="Gaussian fit",
                        line={"color": INK, "width": 2.4})
        _box(fig, "<b>Curve fit results</b><br>y = y<sub>0</sub> + A e<sup>−((x−x₀)/w)²</sup>"
                  f"<br>y<sub>0</sub> = {fit.baseline:.2f}<br>A = {fit.height:.1f}"
                  f"<br>x<sub>0</sub> = {_pm(fit.center, fit.center_sd)} mV"
                  f"<br>w = {fit.sigma * np.sqrt(2):.2f} mV"
                  f"<br>χ² = {fit.chi2:.1f} / {fit.dof}"
                  f"<br><b>59.54 keV / x<sub>0</sub> = {_pm(fit.gain, fit.gain_sd)} keV/V</b>",
             0.015, 0.975, "left")
    fig.update_xaxes(**_axis(title={"text": "Pulse height (mV)"}, range=[edges[0], edges[-1]]))
    fig.update_yaxes(**_axis(title={"text": f"Counts per {step:g} mV"},
                             range=[0, 1.25 * max(counts.max(initial=1), 1)]))
    return _finish(fig, "Detector calibration with Am-241", name, 480)


# --- Filter scan ------------------------------------------------------------


def scan_map(rises, tops, values, label: str, title: str, name: str, now, best) -> go.Figure:
    values = np.asarray(values, float)
    fig = go.Figure()
    fig.add_heatmap(x=[str(v) for v in rises], y=[str(v) for v in tops], z=values,
                    colorscale="Viridis", texttemplate="%{z:.2f}", textfont={"size": 13},
                    colorbar={"title": {"text": label, "side": "right"}, "outlinewidth": 1,
                              "outlinecolor": INK, "ticks": "outside"},
                    hovertemplate="Rise %{x}, top %{y}: %{z:.3f}<extra></extra>")
    for point, text, color in ((now, "In use", RED), (best, "Best", INK)):
        if point and point[0] in rises and point[1] in tops:
            fig.add_scatter(x=[str(point[0])], y=[str(point[1])], mode="markers", name=text,
                            marker={"symbol": "square-open", "size": 46 if text == "Best" else 38,
                                    "color": color, "line": {"width": 3}})
    fig.update_xaxes(**_axis(title={"text": "Rise time (samples)"}, type="category",
                             minor={"ticks": ""}))
    fig.update_yaxes(**_axis(title={"text": "Flat top (samples)"}, type="category",
                             minor={"ticks": ""}))
    _finish(fig, title, name, 500,
            legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 112})
    return fig


# --- Lifetime ---------------------------------------------------------------


def lifetime_fit(
    length, ratio, sd, result: Lifetime | None, method: str, counting: str, names: list[str],
    title: str = "Neutron lifetime from the rate ratio",
) -> go.Figure:
    """Rate ratio against trap length with the residuals above."""
    length, ratio, sd = (np.asarray(v, float) for v in (length, ratio, sd))
    color, symbol = METHOD_COLORS[method], METHOD_SYMBOLS[method]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.24, 0.76],
                        vertical_spacing=0.035)
    room = 0.08 * (np.ptp(length) or 5)
    limits = [length.min() - 1.5 * room, length.max() + 1.5 * room]
    marker = {"symbol": symbol, "size": 9, "color": color}
    if result is not None:
        x = np.linspace(*limits, 200)
        y, band = result.line.at(x), result.line.error_at(x)
        fig.add_scatter(x=np.r_[x, x[::-1]], y=1e3 * np.r_[y - band, (y + band)[::-1]],
                        fill="toself", fillcolor="rgba(0,0,0,0.10)", line={"width": 0},
                        name="1σ band of the fit", hoverinfo="skip", row=2, col=1)
        fig.add_scatter(x=x, y=1e3 * y, mode="lines", name="Weighted line fit",
                        line={"color": INK, "width": 1.8}, row=2, col=1)
        left = 1e6 * (ratio - result.line.at(length))
        fig.add_scatter(x=length, y=left, mode="markers", showlegend=False, marker=marker,
                        error_y={"type": "data", "array": 1e6 * sd, "color": color,
                                 "thickness": 1.4, "width": 5}, row=1, col=1)
        fig.add_hline(y=0, line={"color": INK, "width": 1.2}, row=1, col=1)
        far = 1.25 * np.nanmax(np.abs(left) + 1e6 * sd)
        fig.update_yaxes(range=[-far, far], row=1, col=1)
        line = result.line
        _box(fig, "<b>Curve fit results</b><br>y = c + m L"
                  f"<br>c = {_pm(line.intercept, line.intercept_sd)}"
                  f"<br>m = {_pm(line.slope, line.slope_sd)} cm<sup>−1</sup>"
                  f"<br>χ² = {line.chi2:.2f} for {line.dof} degrees of freedom"
                  "<br><br><b>τ<sub>n</sub> = 1 / (m ε<sub>0</sub>v<sub>th</sub>) = "
                  f"{result.seconds:.1f} ± {result.sd:.1f} s</b>",
             0.985, 0.03, "right", "bottom", 13)
    fig.add_scatter(x=length, y=1e3 * ratio, mode="markers", name=counting, marker=marker,
                    text=names, error_y={"type": "data", "array": 1e3 * sd, "color": color,
                                         "thickness": 1.6, "width": 6},
                    hovertemplate="%{text}<br>L = %{x:.2f} cm<br>%{y:.4f} × 10⁻³<extra></extra>",
                    row=2, col=1)
    fig.update_xaxes(**_axis(range=limits))
    fig.update_yaxes(**_axis())
    fig.update_xaxes(title_text="Trap length L (cm)", row=2, col=1)
    fig.update_yaxes(title_text="Residual<br>(10⁻⁶)", row=1, col=1)
    fig.update_yaxes(title_text="Proton rate / (α + t) rate (10⁻³)", row=2, col=1)
    return _finish(fig, title, f"{METHOD_NAMES[method]}, {counting[0].lower()}{counting[1:]}", 640,
                   legend={"x": 0.015, "xanchor": "left", "y": 0.72})


def compare_lifetimes(table: pd.DataFrame, reference: float | None = None) -> go.Figure:
    """Lifetimes of the three methods with both ways of counting."""
    fig = go.Figure()
    places = {m: i for i, m in enumerate(METHOD_NAMES)}
    for key, shift, label, symbol, color in (
        ("poisson", -0.12, "Timing spectrum, Poisson corrected", "circle", BLUE),
        ("direct", 0.12, "Direct count from the energy peaks", "square", RED),
    ):
        part = table[table["counting"] == key]
        fig.add_scatter(x=[places[m] + shift for m in part["method"]], y=part["lifetime"],
                        mode="markers", name=label,
                        marker={"symbol": symbol, "size": 12, "color": color},
                        error_y={"type": "data", "array": part["lifetime_sd"], "color": color,
                                 "thickness": 1.6, "width": 7})
    low = np.nanmin(table["lifetime"] - table["lifetime_sd"])
    high = np.nanmax(table["lifetime"] + table["lifetime_sd"])
    if reference:
        fig.add_scatter(x=[-0.6, 2.6], y=[reference] * 2, mode="lines",
                        name=f"Put into the artificial data, {reference:g} s",
                        line={"color": INK, "width": 1.6, "dash": "dash"})
        low, high = min(low, reference), max(high, reference)
    room = (high - low) or 1
    fig.update_xaxes(**_axis(title={"text": "Extraction method"}, tickvals=list(places.values()),
                             ticktext=[METHOD_NAMES[m] for m in places], range=[-0.6, 2.6],
                             minor={"ticks": ""}))
    fig.update_yaxes(**_axis(title={"text": "Neutron lifetime (s)"},
                             range=[low - 0.15 * room, high + 0.75 * room]))
    return _finish(fig, "Lifetime with each method",
                   "The six points share the same events, so their errors are correlated", 460)


def against_setting(
    x, y, sd, line: Line | None, span, x_label: str, y_label: str, title: str, method: str,
    names: list[str],
) -> go.Figure:
    """A result against any trap setting, for the systematic tests."""
    x, y, sd = (np.asarray(v, float) for v in (x, y, sd))
    color = METHOD_COLORS[method]
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="markers", name="Series", text=names,
                    marker={"symbol": METHOD_SYMBOLS[method], "size": 10, "color": color},
                    error_y={"type": "data", "array": sd, "color": color, "thickness": 1.5,
                             "width": 6},
                    hovertemplate="%{text}<br>%{x:g}: %{y:.5g}<extra></extra>")
    if line is not None:
        ends = np.array(span, float)
        fig.add_scatter(x=ends, y=line.at(ends), mode="lines", name="Weighted line fit",
                        line={"color": INK, "width": 1.8})
        _box(fig, f"y = a + b x<br>a = {_pm(line.intercept, line.intercept_sd)}"
                  f"<br>b = {_pm(line.slope, line.slope_sd)}<br>χ² = {line.chi2:.2f}"
                  f" for {line.dof} degrees of freedom", 0.015, 0.975, "left")
    low, high = np.nanmin(y - sd), np.nanmax(y + sd)
    room = (high - low) or abs(high) or 1
    fig.update_xaxes(**_axis(title={"text": x_label}))
    fig.update_yaxes(**_axis(title={"text": y_label}, range=[low - 0.2 * room,
                                                             high + 0.6 * room]))
    return _finish(fig, title, METHOD_NAMES[method], 480)


def system_readings(table: pd.DataFrame, columns: list[str], name: str) -> go.Figure:
    """Slow readings from a _4 file, one panel for each."""
    rows = len(columns)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.35 / max(rows, 4))
    for i, column in enumerate(columns, start=1):
        fig.add_scatter(x=table["time_utc"], y=table[column], mode="lines+markers", row=i, col=1,
                        name=column.replace("_", " ").capitalize(),
                        marker={"size": 4, "color": BLUE}, line={"width": 1.2, "color": BLUE})
        fig.update_yaxes(title_text=column.replace("_", " ").capitalize(), row=i, col=1)
    fig.update_xaxes(**_axis())
    fig.update_yaxes(**_axis())
    fig.update_xaxes(title_text="Time (UTC)", row=rows, col=1)
    return _finish(fig, "System readings", name, 170 + 170 * rows, showlegend=False)


# --- Stability and pulse shape ---------------------------------------------


def scan_curve(
    table: pd.DataFrame, x, now: float, x_label: str, counting: str, title: str, name: str,
    method: str,
) -> go.Figure:
    """Protons counted for many positions of a window edge or an energy cut.

    The lower plot shows the change from the value in use. Both counts share
    most of their events, so the error of the change is the square root of the
    difference of the two variances.
    """
    color = METHOD_COLORS[method]
    x, y, sd = (np.asarray(v, float) for v in (x, table[counting], table[f"{counting}_sd"]))
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(sd)
    x, y, sd = x[good], y[good], sd[good]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45],
                        vertical_spacing=0.05)
    marker = {"symbol": METHOD_SYMBOLS[method], "size": 7, "color": color}
    fig.add_scatter(x=x, y=y, mode="lines+markers", name="Protons", marker=marker,
                    line={"color": color, "width": 1.4}, row=1, col=1)
    here, here_sd = np.interp(now, x, y), np.interp(now, x, sd)
    change, change_sd = y - here, np.sqrt(np.abs(sd**2 - here_sd**2))
    fig.add_scatter(x=x, y=change, mode="markers", name="Change", showlegend=False, marker=marker,
                    error_y={"type": "data", "array": change_sd, "color": color, "thickness": 1.3,
                             "width": 4}, row=2, col=1)
    fig.add_hrect(y0=-here_sd, y1=here_sd, fillcolor="rgba(0,0,0,0.09)", line_width=0,
                  layer="below", row=2, col=1)
    fig.add_scatter(x=[None], y=[None], mode="lines", name="Counting error of the value in use",
                    line={"color": "rgba(0,0,0,0.18)", "width": 9}, row=1, col=1)
    for row in (1, 2):
        fig.add_vline(x=now, line={"color": RED, "width": 1.6, "dash": "dash"}, row=row, col=1)
    fig.add_annotation(x=now, y=0.04, yref="y domain", yanchor="bottom", text="In use",
                       xshift=-10, textangle=-90, showarrow=False, font={"color": RED})
    fig.update_xaxes(**_axis())
    fig.update_xaxes(title_text=x_label, row=2, col=1)
    fig.update_yaxes(**_axis(tickformat=",d"))
    fig.update_yaxes(title_text="Protons", row=1, col=1)
    reach = 3.2 * max(here_sd, 1.0)
    fig.update_yaxes(title_text="Change from<br>the value in use", range=[-reach, reach], row=2,
                     col=1)
    return _finish(fig, title, f"{name}, {METHOD_NAMES[method]}", 600,
                   legend=BOTTOM_LEGEND, margin={"l": 100, "b": 112})


def run_trends(table: pd.DataFrame, energy: EnergyUnit, time: TimeUnit, method: str,
               name: str) -> go.Figure:
    """Four quantities that should not move from run to run."""
    panels = (
        ("energy", f"Single-proton energy ({energy.short})", energy.scale, 0.0),
        ("time", f"Arrival time ({time.short})", time.step, float(time.show(0))),
        ("baseline", "Baseline (a.u.)", 1.0, 0.0),
        ("noise", "Noise RMS (a.u.)", 1.0, 0.0),
    )
    fig = make_subplots(rows=2, cols=2, shared_xaxes=True, horizontal_spacing=0.11,
                        vertical_spacing=0.07)
    color = METHOD_COLORS[method]
    size, thick, cap = _marks_for(len(table))
    for i, (key, label, scale, shift) in enumerate(panels):
        row, col = i // 2 + 1, i % 2 + 1
        y, sd = table[key] * scale + shift, table[f"{key}_sd"] * scale
        fig.add_scatter(x=table["run"], y=y, mode="markers", row=row, col=col, showlegend=False,
                        marker={"color": color, "size": size, "symbol": METHOD_SYMBOLS[method]},
                        error_y={"type": "data", "array": sd, "color": color, "thickness": thick,
                                 "width": cap})
        if np.isfinite(y).any():
            fig.add_hline(y=float(np.nanmean(y)), line={"color": INK, "width": 1.3, "dash": "dash"},
                          row=row, col=col)
        fig.update_yaxes(title_text=label, row=row, col=col)
    fig.update_xaxes(**_axis(tickformat="d"))
    fig.update_yaxes(**_axis(exponentformat="none", separatethousands=True))
    for col in (1, 2):
        fig.update_xaxes(title_text="Run number", row=2, col=col)
    return _finish(fig, "Stability from run to run", f"{name}, {METHOD_NAMES[method]}", 620)


def peak_fits(
    marks: pd.DataFrame, gates: Gates, fits: pd.DataFrame, energy: EnergyUnit, method: str,
    name: str, width: float,
) -> go.Figure:
    """Gaussians on the proton peaks, and the peak position for each number of protons."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.64, 0.36], horizontal_spacing=0.11)
    top = energy.show(float(fits["high"].max()) * 1.12) if len(fits) else 100.0
    edges = energy_bins(energy, width, top)
    table = spectrum(marks, gates, edges, energy.scale)
    x, y = _steps(edges, table["net"], 0.1)
    color = METHOD_COLORS[method]
    fig.add_scatter(x=x, y=y, mode="lines", name="Background subtracted", row=1, col=1,
                    line={"color": color, "width": 1.4}, fill="tozeroy",
                    fillcolor=_fade(color, 0.12))
    for r in fits.itertuples():
        dense = np.linspace(r.low, r.high, 200)
        height = gaussian(dense, 0, r.height * width / energy.scale, r.center,
                          r.sigma * np.sqrt(2))
        fig.add_scatter(x=energy.show(dense), y=np.maximum(height, 0.1), mode="lines", row=1,
                        col=1, name="Gaussian fits", showlegend=r.protons == 1,
                        line={"color": RED, "width": 2.4})
    high = max(float(table["net"].max()), 10)
    fig.update_xaxes(**_axis(title={"text": energy.label}, range=[0, top]), row=1, col=1)
    fig.update_yaxes(**_axis(title={"text": f"Net counts per {width:g} {energy.short}"},
                             type="log", dtick=1, exponentformat="power",
                             range=_log_range(high)), row=1, col=1)
    k = fits["protons"].to_numpy()
    fig.add_scatter(x=k, y=energy.show(fits["center"].to_numpy()), mode="markers", row=1, col=2,
                    showlegend=False,
                    marker={"color": color, "size": 10, "symbol": METHOD_SYMBOLS[method]},
                    error_y={"type": "data", "array": fits["center_sd"] * energy.scale,
                             "color": color, "thickness": 1.5, "width": 6})
    if len(fits):
        first = energy.show(float(fits["center"].iloc[0]))
        ends = np.array([0.0, k.max() + 0.5])
        fig.add_scatter(x=ends, y=first * ends, mode="lines", row=1, col=2,
                        name="Multiples of the first peak", line={"color": INK, "dash": "dash",
                                                                  "width": 1.3})
    fig.update_xaxes(**_axis(title={"text": "Protons in one opening"}, dtick=1,
                             range=[0, (k.max() if len(k) else 1) + 0.5], minor={"ticks": ""}),
                     row=1, col=2)
    fig.update_yaxes(**_axis(title={"text": f"Peak position ({energy.short})"}, rangemode="tozero"),
                     row=1, col=2)
    fig = _finish(fig, "Proton peaks in the energy spectrum", f"{name}, {METHOD_NAMES[method]}",
                  500, legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 112})
    return fig


def proton_trap(table: pd.DataFrame, name: str, subtitle: str, count: float, first: int, door: int,
                length_cm: float) -> go.Figure:
    """The electrodes along the axis: door, grounded trap, mirror and the ones not in use.

    The door is at the upstream end. The place of the mirror depends on the number
    of grounded electrodes, so without that number no electrode gets a color.
    """
    known = bool(np.isfinite(count)) and count >= 1
    last = first + int(count) - 1 if known else 0
    left = np.concatenate([[0], np.cumsum(table["electrode_mm"] + table["spacer_mm"])[:-1]]) / 10
    right = left + table["electrode_mm"].to_numpy() / 10
    colors = {"Door, high voltage": "#d95f02", "Trap, grounded": BLUE,
              "Mirror, high voltage": "#8e3bb0", "Not used": "#b9bfc8"}
    fig, ends = go.Figure(), {}
    for number, a, b in zip(table["electrode"], left, right, strict=True):
        part = "Not used"
        if known and first - door <= number < first:
            part = "Door, high voltage"
        elif known and first <= number <= last:
            part = "Trap, grounded"
        elif known and last < number <= last + door:
            part = "Mirror, high voltage"
        ends[part] = (ends.get(part, (a, b))[0], b)
        for y0, y1 in ((0.62, 1.0), (-1.0, -0.62)):
            fig.add_shape(type="rect", x0=a, x1=b, y0=y0, y1=y1, line_width=0,
                          fillcolor=colors[part])
        fig.add_annotation(x=(a + b) / 2, y=0.81, text=f"<b>{int(number)}</b>", showarrow=False,
                           font={"size": 12, "color": "white"})
    for part in colors if known else ():
        if part in ends:
            fig.add_scatter(x=[None], y=[None], mode="markers", name=part,
                            marker={"symbol": "square", "size": 13, "color": colors[part]})
    end = float(right[-1])
    if known and "Trap, grounded" in ends:
        a, b = ends["Trap, grounded"]
        fig.add_shape(type="rect", x0=a, x1=b, y0=-0.42, y1=0.42, line_width=0,
                      fillcolor=_fade(BLUE, 0.13))
        fig.add_annotation(x=(a + b) / 2, y=0, text="trapped protons", showarrow=False,
                           font={"color": BLUE})
        for x, ax in ((a, b), (b, a)):
            fig.add_annotation(x=x, ax=ax, y=1.32, ay=1.32, xref="x", yref="y", axref="x",
                               ayref="y", text="", showarrow=True, arrowhead=2, arrowwidth=1.4)
        fig.add_annotation(x=(a + b) / 2, y=1.4, yanchor="bottom", showarrow=False,
                           text=f"<b>{int(count)} grounded electrodes, {length_cm:.3f} cm</b>",
                           font={"size": 15, "color": BLUE})
        for part in ("Door, high voltage", "Mirror, high voltage"):
            if part in ends:
                fig.add_annotation(x=sum(ends[part]) / 2, y=1.05, yanchor="bottom",
                                   text=f"<b>{part.split(',')[0].lower()}</b>", showarrow=False,
                                   font={"color": colors[part]})
        fig.add_annotation(x=a - 0.02 * end, ax=0, y=0, ay=0, xref="x", yref="y", axref="x",
                           ayref="y", text="", showarrow=True, arrowhead=2, arrowwidth=1.4,
                           arrowcolor=GRAY)
        fig.add_annotation(x=0, y=0.03, xanchor="left", yanchor="bottom", text="neutron beam",
                           showarrow=False, font={"size": 13, "color": GRAY})
    else:
        fig.add_annotation(x=end / 2, y=0, showarrow=False, font={"size": 16, "color": RED},
                           text="<b>How many electrodes does this trap have?</b><br>Type the "
                                "number of central electrodes on the page Series and trap.")
    fig.update_xaxes(showline=True, linecolor=INK, ticks="outside", showgrid=False,
                     zeroline=False, range=[-0.02 * end, 1.02 * end],
                     title={"text": "Position along the trap (cm)", "standoff": 12})
    fig.update_yaxes(visible=False, range=[-1.15, 1.75])
    fig = _finish(fig, name, subtitle, 470, legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"l": 34, "b": 108})
    return fig


def waveform_pile(pile: dict, channel: str, time: TimeUnit, name: str,
                  colors="Red, as in my dissertation") -> go.Figure:
    """Many waveforms on top of each other with their average."""
    heights, times = pile["heights"], pile["times"]
    fig = go.Figure(_density(
        pile["counts"], time.show((times[1:] + times[:-1]) / 2), (heights[1:] + heights[:-1]) / 2,
        COLOR_MAPS.get(colors, colors), "%{x:.1f}, %{y:.0f}"))
    fig.add_scatter(x=time.show(np.arange(SAMPLES)), y=pile["average"], mode="lines",
                    name="Average", line={"color": "#00b7ff", "width": 2.4})
    fig.update_xaxes(**_axis(title={"text": time.label},
                             range=[time.show(0), time.show(SAMPLES)]))
    fig.update_yaxes(**_axis(title={"text": "Pulse height above the baseline (a.u.)"},
                             range=[heights[0], heights[-1]], tickformat=",d"))
    words = {"spec": "Spec amp", "preamp": "Preamp"}
    return _finish(fig, f"{words[channel]} waveforms on top of each other",
                   f"{name}, {int(pile['number']):,} events", 500, showlegend=True)


def pulse_shape(events: pd.DataFrame, energy: EnergyUnit, method: str, name: str, top: float,
                colors="Red, as in my dissertation") -> go.Figure:
    """Pulse shape against energy. Two protons at different times make a wider pulse."""
    x = energy.show(events[f"{method}_energy"].to_numpy(float))
    if method == TRAP:
        y = events["trap_rising"].to_numpy(float) + events["trap_falling"].to_numpy(float)
        label, limit = "Rising slope + falling slope", (-0.6, 0.6)
    else:
        y = events[f"{method}_fwhm"].to_numpy(float) * 0.1
        middle = np.nanmedian(y) if np.isfinite(y).any() else 14.0
        label, limit = "Full width at half maximum (µs)", (0.6 * middle, 1.8 * middle)
    good = np.isfinite(x) & np.isfinite(y)
    ex, ey = np.linspace(0, top, 201), np.linspace(*limit, 141)
    counts, _, _ = np.histogram2d(y[good], x[good], bins=(ey, ex))
    fig = go.Figure(_density(counts, (ex[1:] + ex[:-1]) / 2, (ey[1:] + ey[:-1]) / 2,
                             COLOR_MAPS.get(colors, colors), "%{x:.1f}, %{y:.2f}"))
    fig.update_xaxes(**_axis(title={"text": energy.label}, range=[0, top]))
    fig.update_yaxes(**_axis(title={"text": label}, range=list(limit)))
    return _finish(fig, "Pulse shape against energy", f"{name}, {METHOD_NAMES[method]}", 500)


def without_one(table: pd.DataFrame, value: float, sd: float, method: str,
                counting: str) -> go.Figure:
    """Lifetime with each series left out in turn."""
    color = METHOD_COLORS[method]
    fig = go.Figure()
    fig.add_hrect(y0=value - sd, y1=value + sd, fillcolor="rgba(0,0,0,0.09)", line_width=0,
                  layer="below")
    fig.add_hline(y=value, line={"color": INK, "width": 1.5})
    fig.add_scatter(x=table["left_out"], y=table["lifetime"], mode="markers", name="One left out",
                    marker={"symbol": METHOD_SYMBOLS[method], "size": 10, "color": color},
                    error_y={"type": "data", "array": table["lifetime_sd"], "color": color,
                             "thickness": 1.5, "width": 6})
    low = min(float((table["lifetime"] - table["lifetime_sd"]).min()), value - sd)
    high = max(float((table["lifetime"] + table["lifetime_sd"]).max()), value + sd)
    room = high - low
    fig.update_xaxes(**_axis(title={"text": "Series left out"}, minor={"ticks": ""},
                             type="category"))
    fig.update_yaxes(**_axis(title={"text": "Neutron lifetime (s)"},
                             range=[low - 0.1 * room, high + 0.35 * room]))
    _box(fig, f"All series: {value:.1f} ± {sd:.1f} s", 0.015, 0.975, "left")
    return _finish(fig, "Does one series decide the result?",
                   f"{METHOD_NAMES[method]}, {counting[0].lower()}{counting[1:]}", 440,
                   showlegend=True)


def records(table: pd.DataFrame, method: str, name: str) -> go.Figure:
    """Where every record of a series ends up, on a logarithmic scale."""
    table = table[(table["place"] != "Trap openings without a record") & (table["records"] > 0)]
    table = table.iloc[::-1]
    colors = [GRAY if p == "All records" else GREEN if p == "Background window only"
              else PINK if "protons in" in p or "proton in" in p
              else "#d95f02" if p.startswith("Signal") else BLUE for p in table["place"]]
    return _bars(table["place"], table["records"], colors, "Where every record goes",
                 f"{name}, {METHOD_NAMES[method]}", 290)


def second_look(table: pd.DataFrame, method: str, name: str) -> go.Figure:
    """Records of the signal window that need a second look."""
    table = table.iloc[::-1]
    colors = [GRAY if q == "Signal window, all records" else "#d95f02" for q in table["question"]]
    return _bars(table["question"], table["records"], colors, "Records that need a second look",
                 f"{name}, {METHOD_NAMES[method]}", 360)


def _bars(names, counts, colors, title: str, subtitle: str, left: int) -> go.Figure:
    """Horizontal bars with a name and a number each, on a logarithmic scale."""
    fig = go.Figure()
    fig.add_bar(x=np.maximum(counts, 0.5), y=names, orientation="h", showlegend=False,
                marker={"color": colors, "line": {"color": INK, "width": 0.8}},
                text=[f"{n:,}" for n in counts], textposition="outside",
                textfont={"size": 13}, cliponaxis=False,
                hovertemplate="%{y}: %{text}<extra></extra>")
    fig.update_xaxes(**_axis(title={"text": "Records"}, type="log", exponentformat="power",
                             dtick=1, range=[np.log10(0.5), np.log10(max(*counts, 10)) + 0.7]))
    fig.update_yaxes(**_axis(minor={"ticks": ""}, ticks=""))
    return _finish(fig, title, subtitle, 190 + 32 * len(names), margin={"l": left})


def changes(table: pd.DataFrame, counting: str, label: str, method: str, name: str) -> go.Figure:
    """Change of the proton count for each changed choice, in percent."""
    first, rest = table.iloc[0], table.iloc[1:].iloc[::-1]
    unit = 100 / first[counting]
    fig = go.Figure()
    band = first[f"{counting}_sd"] * unit
    fig.add_vrect(x0=-band, x1=band, fillcolor="rgba(0,0,0,0.09)", line_width=0, layer="below")
    fig.add_vline(x=0, line={"color": INK, "width": 1.4})
    x, sd = rest[f"{counting}_change"] * unit, rest[f"{counting}_change_sd"] * unit
    color = METHOD_COLORS[method]
    fig.add_scatter(x=x, y=rest["change"], mode="markers", showlegend=False,
                    marker={"symbol": METHOD_SYMBOLS[method], "size": 11, "color": color},
                    error_x={"type": "data", "array": sd, "color": color, "thickness": 1.6,
                             "width": 6},
                    hovertemplate="%{y}: %{x:.3f} %<extra></extra>")
    reach = 1.15 * max(float((x.abs() + sd).max()), band)
    fig.update_xaxes(**_axis(title={"text": "Change of the proton count (%)"},
                             range=[-reach, reach]))
    fig.update_yaxes(**_axis(minor={"ticks": ""}))
    return _finish(
        fig, "The count with one choice changed",
        f"{name}, {METHOD_NAMES[method]}, {label[0].lower()}{label[1:]}. "
        f"The gray band is the counting error of {first[counting]:,.0f} ± "
        f"{first[f'{counting}_sd']:,.0f} protons", 200 + 30 * len(rest), margin={"l": 330})


def same_number(table: np.ndarray, percent: float, one: str, two: str, name: str) -> go.Figure:
    """Protons in one opening from two methods."""
    marks = ["0", "1", "2", "3", "4 or more"]
    fig = go.Figure()
    shown = np.log10(np.maximum(table.T, 0.5))
    fig.add_heatmap(x=marks, y=marks, z=shown, colorscale="Blues", showscale=False,
                    text=[[f"{n:,}" for n in row] for row in table.T], texttemplate="%{text}",
                    textfont={"size": 15}, xgap=2, ygap=2,
                    hovertemplate="%{x} and %{y}: %{text}<extra></extra>")
    fig.update_xaxes(**_axis(title={"text": f"Protons from the {_small(METHOD_NAMES[one])}"},
                             type="category", minor={"ticks": ""}, ticks=""))
    fig.update_yaxes(**_axis(title={"text": f"Protons from the {_small(METHOD_NAMES[two])}"},
                             type="category", minor={"ticks": ""}, ticks=""))
    return _finish(fig, "Do two methods see the same protons?",
                   f"{name}, signal window. Same number in {percent:.2f} % of the records", 520)


def _small(name: str) -> str:
    return name if name.startswith("Gauss") else name[0].lower() + name[1:]


def outside(marks: pd.DataFrame, gates: Gates, early: tuple[float, float], energy: EnergyUnit,
            method: str, name: str, top: float, log: bool = True) -> go.Figure:
    """Energy spectra before and after the arrival peak, on the same length of time."""
    edges = energy_bins(energy, top / 100, top)
    time, shown = marks["time"], energy.show(marks["energy"])
    first = (time >= early[0]) & (time < min(early[1], gates.signal[0]))
    scale = (gates.background[1] - gates.background[0]) / max(
        min(early[1], gates.signal[0]) - early[0], 1)
    before = np.histogram(shown[first], edges)[0] * scale
    after = np.histogram(shown[marks["background"]], edges)[0]
    fig = go.Figure()
    for counts, label, color in ((before, "Early window, scaled to the same length", "#8e3bb0"),
                                 (after, "Background window", GREEN)):
        x, y = _steps(edges, counts, 0.1 if log else None)
        fig.add_scatter(x=x, y=y, mode="lines", name=label, line={"color": color, "width": 1.8},
                        fill="tozeroy", fillcolor=_fade(color, 0.12))
    if gates.bands:
        for edge in (gates.bands[0][0], gates.bands[-1][1]):
            if energy.show(edge) < top:
                fig.add_vline(x=energy.show(edge),
                              line={"color": GRAY, "width": 1.4, "dash": "dash"})
    high = max(float(before.max()), float(after.max()), 1.0)
    fig.update_xaxes(**_axis(title={"text": energy.label}, range=[0, top]))
    fig.update_yaxes(**_axis(
        title={"text": f"Counts per {top / 100:g} {energy.short}"},
        **({"type": "log", "range": _log_range(high), "exponentformat": "power", "dtick": 1}
           if log else {"range": [0, 1.35 * high]})))
    return _finish(fig, "Pulses outside of the arrival peak",
                   f"{name}, {METHOD_NAMES[method]}", 500)


def rate_scatter(table: pd.DataFrame, line: Line | None, method: str, name: str) -> go.Figure:
    """Proton rate against neutron rate, one point for each run."""
    color = METHOD_COLORS[method]
    size, thick, _ = _marks_for(len(table))
    fig = go.Figure()
    fig.add_scatter(
        x=table["neutron_rate"], y=table["proton_rate"], mode="markers", name="Run",
        text=table["run"], marker={"color": color, "size": size + 2,
                                   "symbol": METHOD_SYMBOLS[method]},
        error_y={"type": "data", "array": table["proton_rate_sd"], "color": color,
                 "thickness": thick, "width": 0},
        hovertemplate="Run %{text}<br>%{x:.2f}, %{y:.4f}<extra></extra>")
    if line is not None:
        x = np.array([table["neutron_rate"].min(), table["neutron_rate"].max()])
        fig.add_scatter(x=x, y=line.slope * x, mode="lines", name="Constant ratio",
                        line={"color": INK, "width": 1.7})
    fig.update_xaxes(**_axis(title={"text": "Alpha + triton rate (1/s)"}))
    fig.update_yaxes(**_axis(title={"text": "Proton rate (1/s)"}))
    return _finish(fig, "Do the protons follow the beam?", f"{name}, {METHOD_NAMES[method]}", 440)


# --- More from the neutron files -------------------------------------------

DETECTOR_COLORS = (BLUE, RED, GREEN, "#d98200")
DETECTOR_SYMBOLS = ("circle", "square", "diamond", "triangle-up")


def monitor_regions(table: pd.DataFrame, name: str) -> go.Figure:
    """Counts between the thresholds of each detector."""
    fig = go.Figure()
    regions = (("pre_alpha", "Below the alphas, c1 − c2", "#9aa3b2"),
               ("alpha", "Alphas, c2 − c3", BLUE), ("triton", "Tritons, c3 − c4", RED),
               ("post_triton", "Above the tritons, c4", "#d98200"))
    sums = table.groupby("detector")[[r[0] for r in regions]].sum()
    for key, label, color in regions:
        fig.add_bar(x=[f"Detector {d}" for d in sums.index], y=sums[key], name=label,
                    marker={"color": _fade(color, 0.6) if color.startswith("#") else color,
                            "line": {"color": color, "width": 1.4}},
                    error_y={"type": "data", "array": np.sqrt(sums[key]), "color": INK,
                             "thickness": 1.1, "width": 4})
    high = max(float(sums.to_numpy().max(initial=1)), 10)
    low = max(float(sums.to_numpy().min(initial=1)), 1)
    fig.update_xaxes(**_axis(minor={"ticks": ""}, title={"text": "Neutron monitor detector"}))
    fig.update_yaxes(**_axis(title={"text": "Counts"}, type="log", dtick=1,
                             exponentformat="power",
                             range=[np.floor(np.log10(low)), np.log10(high * 2.5)]))
    fig = _finish(fig, "Counts between the four thresholds", name, 470, barmode="group",
                  legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 122})
    return fig


def monitor_pulls(table: pd.DataFrame, name: str) -> go.Figure:
    """Spread of the difference between alphas and tritons."""
    values = table["sigmas"].dropna().to_numpy()
    edges = np.arange(-5, 5.01, 0.4)
    counts, _ = np.histogram(values, edges)
    x, y = _steps(edges, counts)
    fig = go.Figure()
    fig.add_scatter(x=x, y=y, mode="lines", name="Runs and detectors", fill="tozeroy",
                    line={"color": BROWN, "width": 1.5}, fillcolor=_fade(BROWN, 0.22))
    dense = np.linspace(-5, 5, 300)
    expected = len(values) * 0.4 * np.exp(-0.5 * dense**2) / np.sqrt(2 * np.pi)
    fig.add_scatter(x=dense, y=expected, mode="lines", name="Expected from counting",
                    line={"color": INK, "width": 2})
    if len(values) > 1:
        _box(fig, f"Mean = {values.mean():.3f}<br>Standard deviation = {values.std(ddof=1):.3f}"
                  f"<br>Number = {len(values):,}".replace("-", "−"), 0.015, 0.975, "left")
    top = max(counts.max(initial=1), expected.max(initial=1))
    fig.update_xaxes(**_axis(title={"text": "(Alphas − tritons) / standard deviation"},
                             range=[-5, 5]))
    fig.update_yaxes(**_axis(title={"text": "Number of measurements"}, range=[0, 1.45 * top]))
    return _finish(fig, "Difference between alphas and tritons", name, 440)


def neutron_ways(table: pd.DataFrame, name: str) -> go.Figure:
    """Neutron count from alphas, from tritons and from both, for each detector."""
    fig = go.Figure()
    rows = table[table["detector"] != "all"]
    x = np.arange(len(rows), dtype=float)
    reference = rows["from_both"].to_numpy(float)
    for key, label, symbol, color, shift in (
        ("from_alphas", "Twice the alphas", "circle", BLUE, -0.15),
        ("from_both", "Alphas + tritons", "diamond", INK, 0.0),
        ("from_tritons", "Twice the tritons", "square", RED, 0.15),
    ):
        fig.add_scatter(x=x + shift, y=100 * (rows[key] / reference - 1), mode="markers",
                        name=label, marker={"symbol": symbol, "size": 11, "color": color},
                        error_y={"type": "data", "array": 100 * rows[f"{key}_sd"] / reference,
                                 "color": color, "thickness": 1.5, "width": 6})
    fig.add_hline(y=0, line={"color": GRAY, "width": 1, "dash": "dash"})
    fig.update_xaxes(**_axis(tickvals=x, ticktext=[f"Detector {d}" for d in rows["detector"]],
                             range=[-0.6, len(rows) - 0.4], minor={"ticks": ""},
                             title={"text": "Neutron monitor detector"}))
    fig.update_yaxes(**_axis(title={"text": "Difference from alphas + tritons (%)"}))
    fig = _finish(fig, "Three ways to count the neutrons", name, 440, legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 118})
    return fig


def monitor_history(history: pd.DataFrame, seconds: float, name: str) -> go.Figure:
    """Alpha + triton rate inside one run, from the running counts."""
    fig = go.Figure()
    at = history["opening"].to_numpy(float)
    step = max(1, len(at) // 25)
    for d in (1, 2, 3, 4):
        count = (history[f"d{d}_c2"] - history[f"d{d}_c4"]).to_numpy(float)[::step]
        where = at[::step]
        got, openings = np.diff(count), np.diff(where)
        fig.add_scatter(
            x=(where[1:] + where[:-1]) / 2, y=got / (openings * seconds), mode="markers",
            name=f"Detector {d}",
            marker={"color": DETECTOR_COLORS[d - 1], "symbol": DETECTOR_SYMBOLS[d - 1], "size": 7},
            error_y={"type": "data", "array": np.sqrt(np.maximum(got, 0)) / (openings * seconds),
                     "color": DETECTOR_COLORS[d - 1], "thickness": 1.1, "width": 0})
    fig.update_xaxes(**_axis(title={"text": "Trap opening in the run"}, tickformat=",d"))
    fig.update_yaxes(**_axis(title={"text": "Pulses between c2 and c4 (1/s)"}))
    fig = _finish(fig, "Neutron monitor inside one run", name, 440, legend=BOTTOM_LEGEND)
    fig.update_layout(margin={"b": 112})
    return fig


def save(fig: go.Figure, path, width: int = 1000, scale: float = 2.5) -> None:
    """Write a figure as PNG, SVG or PDF, following the file ending."""
    fig.write_image(str(path), width=width, height=fig.layout.height or 500, scale=scale)


def quick_event(spec, preamp, settings: Settings) -> dict:
    """Extract one opening for the waveform page."""
    from .extraction import extract

    out = {key: value[0] for key, value in extract(spec, preamp, settings).items()}
    out["spec_baseline"] = spec_maximum(spec, settings.spec)["baseline"][0]
    return out
