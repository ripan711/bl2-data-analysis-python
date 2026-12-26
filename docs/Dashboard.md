# Using the dashboard

## The top of the page

The dark bar names the series, the method and the units. Below it are the protons from the timing spectrum, the protons counted directly, the neutrons and the lifetime. They come from the same calculation as the pages, so each choice changes them at once.

## The sidebar

The choices on the left apply to every page.

- **Energy and time from** selects the spec amp maximum, the Gaussian fit or the trapezoid filter. All plots, counts and fits follow it. Each method keeps its own windows, cut and bands.
- **Count protons from** selects the corrected timing spectrum or the direct count. The rate ratio and the lifetime use this count.
- **Series on screen** selects the series for the plots.
- **Energy axis** and **Time axis** change the units. The windows and bands stay at the same place.

Only the methods that were used for the loaded files appear in the list.

## Your own data

### 1. Read the files

Open **Read files**.

- **Where the files are.** Choose **This computer**, **External drive** or **Google Drive**, go to the folder in the list and press **Use this folder**. You can also paste the path, press **Browse** for the window of your computer, or drop the files on the page. Folders inside the chosen one are searched too. [Google Drive and external drives](Google_Drive.md) has the steps for a Drive. **Look again** finds the new files of a series that is still running.
- **File types.** The proton files end with `_1` and the neutron files with `_6`. Change the numbers if you want other files, for example `_5` for the waveforms of every trap opening.
- **Read.** Choose both kinds of files, only protons or only neutrons. With both, a run is read only when it has a proton file and a neutron file. The page shows the number of each before you start.
- **Series and runs.** Pick the series and write the runs, for example `1-50, 60, 75-80`. You can also limit the number of runs of each series, or clear single runs in the table.
- **Methods.** All three are on at the start. The Gaussian fit takes about four fifths of the time. Leave it out for a first look and add it later at the bottom of the page.
- **Keep the series that are already read, and add the new ones.** Read the folder of one trap length, then the next. A series that is read again replaces its old version. The new files need the same methods and waveform settings.
- **Save after reading.** Each reading gets its own folder with the events, the runs, the neutron counts, the settings and a detailed summary of each series. Choose CSV, text or Igor Pro files for the full event tables.

A run with a damaged file is left out, and the page lists it with the reason. For example, a running count of the neutron monitor can never go down, and a run cannot have more proton records than trap openings.

### 2. Series and trap

Open **Series and trap** and type the number of central electrodes and the trapping time of each series. A `series.csv` in the data folder fills the table by itself, see [Data format](Data_format.md).

Choose the trap above the table.

| Trap | Electrode | Spacer | Electrodes in the door | Table of lengths |
| --- | ---: | ---: | ---: | --- |
| Mark II | 18.6 mm | 3.0 mm | 3 | Measured, Nico et al. (2005) |
| Mark III | 26.6 mm | 4.8 mm | 2 | Nominal, the measured lengths are blinded |
| Another trap | yours | yours | yours | yours |

The trap length is the sum of the lengths in the table, or the number of electrodes times one electrode and one spacer. Every value can be changed. A length typed into the series table replaces both.

The drawing below the table shows the electrodes of the series on screen: the door, the grounded electrodes and the mirror. Then comes a summary of each series. The saved summary keeps up with your changes. The runs of the series on screen are at the bottom of the page, and single ones can be switched off.

### 3. Count and fit

1. Look at the arrival time spectrum and set the windows on the **Proton count** page.
2. Check the alpha to triton ratio on the **Neutron monitor** page.
3. Move the windows on the **Stability checks** page and see if the count stays the same.
4. Look at the fit on the **Neutron lifetime** page and type the systematic corrections.

A saved analysis opens again without reading the waveforms, and all choices come back with it. **Save my choices** on the **Save results** page writes only the choices, so you can use the same ones for other series. The program only reads the `.dat` files. It never writes to them.

## The pages

| Page | What it does |
| --- | --- |
| Overview | The main plots and a table of all series |
| Read files | Reads files, opens a saved analysis, makes artificial data |
| Series and trap | Trap, lengths, electrodes, trapping times, summary, runs on and off |
| Waveforms | One trap opening with all three methods and every extracted value, many waveforms together, pulse shape |
| Extraction settings | Settings of the methods, scan of the trapezoid filter, settings file |
| Spectra | Timing, energy and two-dimensional spectra, proton peaks, comparison of the methods |
| Proton count | Windows, cut, bands and both counts |
| Neutron monitor | Alpha to triton ratio, rates, thresholds, three ways to count, rate inside a run |
| Deep count | Where every record goes, the count with one choice changed, events for a second look, two methods compared, pulses outside of the peak |
| Stability checks | Count against the windows and the cut, drifts from run to run, fit without one series |
| Neutron lifetime | Fit against trap length, corrections, comparison of the methods, systematic tests |
| Tables | Events, runs, neutron counts, summary, every method and lifetimes, with download |
| Plot editor | Changes any plot and draws new ones |
| Save results | All plots and tables at once, saved analysis |
| Energy calibration | Am-241 fit and the scale of each method |

![Proton count page](images/dashboard_protons.png)

## The energy and time map

**Style of the map** on the Overview and Spectra pages has two choices. The map can have the energy spectrum above it and the time spectrum on its right, or stand alone with more space.

## The tables

Events, runs and neutron counts are shown for one series at a time, and each series is saved in files of its own. **Summary** has one row for each series with everything that enters the lifetime. **Every method** has the results of all three methods side by side.

## The plot editor

**Edit this plot** below a plot opens it in the editor. The changes also appear on the other pages and in the saved results, unless you switch that off.

- **Text** changes the title, the font, the letter sizes and the place of the legend.
- **Axes** changes the name, the range and the scale of each axis.
- **Curves** changes names, colors, lines and markers.
- **Draw** adds colored areas, lines, arrows and text. You can also choose Box Select above the plot, drag a box with the mouse and color it.
- **Size** sets the width and height in centimeters. There are ready sizes for a journal column, a dissertation page, a slide and a poster.

**My own plot from a table** draws any column as a histogram, points, a line, a 2-D histogram or a 3-D surface. Several layers can share one plot. Conditions such as `spec_window = signal` keep only some rows, and a line or a Gaussian can be fitted.

**Save this design** writes a small file with every change. Open it later, also with other data, to get the same look again.

![Plot editor](images/dashboard_editor.png)

## Taking the numbers to Igor Pro

1. Open **Tables** and choose **Events**, one series and **Igor Pro text**.
2. Press **Make the file** and download it.
3. In Igor Pro choose Data > Load Waves > Load Igor Text.

Each column becomes one wave with a name such as `s9107_spec_energy`. The wave note holds its unit and meaning. [Tables](Tables.md) lists all columns.

## Changing the extraction

The Waveforms page always uses the current settings, so it is the quickest way to see what a change does. The spectra keep the old values until you press **Extract again with the new settings** at the top of the page.

The scan on the Extraction settings page repeats the energy filter for many rise times and flat tops. It shows the width of the single-proton peak and the ratio of double to single protons.

![Waveforms page](images/dashboard_waveforms.png)

## Systematic tests

Type the value of the tested setting, for example the mirror voltage, in the column **Tested setting** of the series table. The **Systematic test** tab then plots the rate ratio, or the lifetime when each value has several trap lengths, against that setting and fits a line over the range you choose.

## Figures

The camera above each plot saves it as a PNG at three times the screen size. The editor saves one plot at an exact size, and **Save results** writes all plots of the current choice at once.

## Without the dashboard

```python
from bl2proton import counting, io, process, settings, tables

files = io.scan_folder("example_data/files")
options = settings.Settings()
events, runs, neutrons = process.read_measurement(files, options, methods=("spec", "trap"))

one, its_runs = events[events["series"] == 9107], runs[runs["series"] == 9107]
windows = counting.presets("trap")["Standard analysis v0.4"]
peak = counting.single_peak(one, "trap", counting.Gates(*windows))
gates = counting.Gates(*windows, bands=counting.bands_from_peak(peak.center))
result = counting.count_protons(one, its_runs, "trap", gates)
print(result.total["poisson"], result.total["direct"])

with open("events_9107.itx", "wb") as file:
    file.write(tables.to_igor(one, "s9107_", tables.EVENT_COLUMNS))
```
