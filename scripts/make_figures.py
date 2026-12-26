"""Draw the figures of the README from the example data.

Usage: python scripts/make_figures.py [folder]

The folder is optional. It holds the waveform files of all 700 runs, from the
tab "Make artificial data" of the dashboard with 100 runs and the seed 2024.
Without it, the scan of the filter uses only the few runs in example_data.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bl2proton import counting as c  # noqa: E402
from bl2proton import deep, studies  # noqa: E402
from bl2proton import figures as F  # noqa: E402
from bl2proton import lifetime as lt  # noqa: E402
from bl2proton.calibration import (  # noqa: E402
    fit_am241,
    gain_from_center,
    kev_per_count,
    read_histogram,  # noqa: E402
)
from bl2proton.io import open_waveforms, scan_folder  # noqa: E402
from bl2proton.monitor import DETECTORS, add_counts, monitor_total, ratio_trend  # noqa: E402
from bl2proton.process import load_analysis, with_waveforms  # noqa: E402
from bl2proton.scan import scan_energy_filter  # noqa: E402
from bl2proton.settings import METHODS, SPEC, TRAP  # noqa: E402
from bl2proton.trap import MARK_II, measured_length_cm  # noqa: E402
from bl2proton.units import EnergyUnit, TimeUnit  # noqa: E402

SHOWN = 9107
images = ROOT / "docs" / "images"
images.mkdir(parents=True, exist_ok=True)

tables, settings = load_analysis(ROOT / "example_data" / "analysis")
events, runs, monitor = tables["events"], tables["runs"], add_counts(tables["monitor"])
if len(sys.argv) > 1:
    files = scan_folder(sys.argv[1])
    runs["path"] = runs["file"].map(files.set_index("file")["path"])
time = TimeUnit.of("us", settings.digitizer)
factor = kev_per_count(settings.digitizer.spec_range_v, gain_from_center(1181.9))
series = sorted(events["series"].unique())
name = f"Series {SHOWN}, 9 electrodes, 20 ms"


def pick(number):
    return events[events["series"] == number], runs[runs["series"] == number]


def gates_for(method, number):
    windows = c.presets(method)["Standard analysis v0.4"]
    peak = c.single_peak(pick(number)[0], method, c.Gates(*windows))
    return c.Gates(*windows, bands=c.bands_from_peak(peak.center)), peak


def draw(figure, file, width=1000):
    F.save(figure, images / f"{file}.png", width, 2)
    print(file)


e, r = pick(SHOWN)
gates, peak = gates_for(SPEC, SHOWN)
count = c.count_protons(e, r, SPEC, gates)
energy = EnergyUnit("kev", factor)
trap_factor = factor * peak.center / gates_for(TRAP, SHOWN)[1].center

kept = with_waveforms(r)
single = (count.marks["signal"] & (count.marks["band"] == 1)).to_numpy()
one = e[single & e["run"].isin(kept["run"]).to_numpy()].iloc[14]
path = r.loc[r["run"] == one["run"], "path"].iloc[0]
record = open_waveforms(path)[int(one["row"])]
spec, preamp = np.array(record["spec"], float), np.array(record["preamp"], float)
found = F.quick_event(spec, preamp, settings)
event = f"Series {SHOWN}, run {int(one['run'])}, record {int(one['row'])}"
draw(F.spec_waveform(spec, found, SPEC, settings, time, energy, event), "spec_amp_waveform", 900)
draw(F.preamp_waveform(preamp, found, TRAP, settings, time, EnergyUnit("kev", trap_factor), event),
     "preamp_waveform", 900)
draw(F.timing_spectrum(count.marks, gates, time, SPEC, name), "timing_spectrum", 900)
draw(F.energy_spectrum(count.marks, gates, energy, SPEC, name, 0.25, 200, peak), "energy_spectrum",
     900)
draw(F.energy_time_map(count.marks, gates, time, energy, SPEC, name, 100 / 220, 100, 8,
                       peak), "energy_time_map")
draw(F.energy_time_surface(count.marks, gates, time, energy, SPEC, name, 1, 65),
     "energy_time_surface", 900)
draw(F.net_spectrum(count.marks, gates, energy, SPEC, name, 0.25, 100), "proton_counting")
draw(F.multiplicity(count, SPEC, name), "protons_per_opening", 900)
draw(F.peak_fits(count.marks, gates, studies.fit_peaks(count.marks, gates, peak.center, peak.sigma),
                 energy, SPEC, name, 0.25), "peak_fits")
draw(F.run_trends(studies.run_trend(e, count.marks, SPEC), energy, time, SPEC, name), "run_trends")
draw(F.pulse_shape(e, energy, SPEC, name, 70), "pulse_shape", 900)
draw(F.records(deep.audit(count, gates, energy.factor), SPEC, name), "record_places", 900)
moved = deep.variants(e, r, SPEC, gates, deep.early_window(SPEC), peak.center, peak.center,
                      peak.sigma, energy.factor)
draw(F.changes(moved, "poisson", "Timing spectrum, Poisson corrected", SPEC, name),
     "count_changes", 1000)
ends = np.arange(gates.signal[0] + 60, 1260, 20)
scan = studies.window_scan(e, r, SPEC, gates, "end", ends)
draw(F.scan_curve(scan, time.show(scan["value"]), time.show(gates.signal[1]),
                  "End of the signal window (µs)", "poisson",
                  "Count against the end of the signal window", name, SPEC), "scan_window_end", 900)
singles = e[single & e["run"].isin(kept["run"]).to_numpy()]
for channel, file in (("spec", "spec_amp_pile"), ("preamp", "preamp_pile")):
    made = studies.pile_waveforms(singles, kept, channel)
    draw(F.waveform_pile(made, channel, time, f"{name}, 1 proton"), file, 900)

compared = {}
for method in METHODS:
    g, p = gates_for(method, SHOWN)
    compared[method] = (c.select(e, method, g), g, p)
draw(F.compare_spectra(compared, name), "three_methods", 900)

rows, ridge = [], []
length = [measured_length_cm(MARK_II.table(), n, 4) for n in range(3, 10)]
for method in METHODS:
    ratios = {"poisson": [], "direct": []}
    for number in series:
        a, b = pick(number)
        g, _ = gates_for(method, number)
        done = c.count_protons(a, b, method, g)
        n, sd = monitor_total(monitor[monitor["series"] == number])
        clock = lt.Timing().exposure(20, done.total["openings"])
        for how, values in ratios.items():
            values.append(lt.rate_ratio(done.total[how], done.total[f"{how}_sd"], n, sd, *clock))
        if method == SPEC:
            edges = np.arange(0, 50.5, 0.5)
            net = c.spectrum(done.marks, g, edges, factor)["net"].to_numpy()
            ridge.append((f"{number - 9098} electrodes", edges, net * 1e5 / n))
    for how, values in ratios.items():
        life = lt.neutron_lifetime(length, *np.transpose(values), lt.Deposit())
        rows.append({"method": method, "counting": how, "lifetime": life.seconds,
                     "lifetime_sd": life.sd})
        print(method, how, f"{life.seconds:.1f} +/- {life.sd:.1f} s, chi2 {life.line.chi2:.2f}")
        if method == SPEC and how == "poisson":
            draw(F.lifetime_fit(length, *np.transpose(values), life, method,
                                "Timing spectrum, Poisson corrected",
                                [f"Series {s}" for s in series]), "lifetime_fit")
draw(F.proton_trap(MARK_II.table(), "Mark II trap, drawn to scale along its axis", name, 9, 4, 3,
                   measured_length_cm(MARK_II.table(), 9, 4)), "proton_trap")
draw(F.compare_lifetimes(pd.DataFrame(rows), 887.7), "lifetime_by_method", 900)
draw(F.spectra_by_length(ridge, energy.label, (0, 50), "Energy spectrum for each trap length",
                         SPEC), "spectra_by_length", 900)
draw(F.alpha_triton(monitor, {d: ratio_trend(monitor, d) for d in DETECTORS}, "All series"),
     "alpha_triton")
draw(F.monitor_regions(monitor, "All series"), "monitor_regions", 900)
draw(F.neutron_ways(studies.neutron_totals(monitor), "All series"), "neutron_ways", 900)
mv, counts = read_histogram((ROOT / "example_data" / "files" / "am241_example.csv").read_bytes())
draw(F.am241(mv, counts, fit_am241(mv, counts, 1100, 1265), "Artificial data"),
     "am241_calibration", 900)

rises, tops = [60, 100, 140, 180, 220, 260], [0, 20, 50, 80, 110, 140]
windows = c.presets(TRAP)["Standard analysis v0.4"]
table = scan_energy_filter(e[e["run"].isin(kept["run"])], kept, settings.trap, rises, tops,
                           c.Gates(*windows), 8000)
grid = table.pivot(index="top", columns="rise", values="fwhm")
best = table.loc[table["fwhm"].idxmin()]
draw(F.scan_map(rises, tops, grid.to_numpy(), "FWHM (%)", "Width of the single-proton peak",
                f"Series {SHOWN}, trapezoid filter, {int(best['events']):,} events", (140, 80),
                (int(best["rise"]), int(best["top"]))), "filter_scan", 900)
