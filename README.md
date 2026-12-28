# BL2 Data Analysis in Python

Ripan Biswas | Python 3.11 to 3.13 | Version 2.3

**How many protons did the detector see, and what neutron lifetime do they give?**

While working on the Beam Neutron Lifetime 2 (BL2) experiment at the National Institute of Standards and Technology (NIST) as a graduate student at Tulane University, I analyzed the experimental data from different perspectives to understand the systematics of the experiment. For this I wrote many procedures, functions and utilities over time, first in Igor Pro. This package is the parallel Python version. It grew while I was analyzing the data with Python too, and here everything is put together in one program.

The program reads the binary files of the digitizer, finds the energy and arrival time of every proton, counts the protons and the neutrons, and fits the lifetime. Everything runs from an interactive dashboard in the browser.

**[Open the dashboard online](https://bl2-data-analysis.streamlit.app/)**, with the synthetic data and nothing to install. If the app is asleep, press the button on the page and wait about a minute.

**[See the Igor Pro version](https://github.com/ripan711/bl2-data-analysis-igor)**, with the same analysis and the same synthetic data in one Igor panel.

[![First view of the dashboard with the four results and the energy and time map](docs/images/dashboard_first_view.png)](docs/images/dashboard_overview.png)

| 1. Pulses from the detector | 2. Protons in energy and time | 3. The neutron lifetime |
| --- | --- | --- |
| [![Many detector pulses of single protons on top of each other](docs/images/spec_amp_pile.png)](docs/images/spec_amp_pile.png) | [![Energy and arrival time of all protons as a surface](docs/images/energy_time_surface.png)](docs/images/energy_time_surface.png) | [![Rate ratio against trap length with a straight line fit](docs/images/lifetime_fit.png)](docs/images/lifetime_fit.png) |

All plots on this page come from **synthetic data**, which the program makes itself: 700 runs with 250,389 events and a lifetime of 887.7 s put in. The program gives back **888.4 ± 6.8 s**. No measured data are in this repository.

[How the experiment works](docs/Experiment.md) · [Using the dashboard](docs/Dashboard.md) · [Methods and equations](docs/Methods.md) · [Deep count](docs/Deep_count.md) · [Tables](docs/Tables.md) · [Data format](docs/Data_format.md) · [Google Drive and external drives](docs/Google_Drive.md) · [Checks](docs/Checks.md)

## At a glance

| Part | What is in it |
| --- | --- |
| Input | Proton files, neutron monitor files and monitoring files, read directly from the binary `.dat` files. Any series, any number of runs, from this computer, an external drive or Google Drive |
| Energy and time | Spec amp maximum, Gaussian fit and trapezoid filter. Use one, two or all three |
| Proton count | Poisson corrected timing spectrum and direct count of one to four protons, with background subtraction |
| Neutron monitor | Alphas and tritons of four detectors, with checks for every run |
| Trap | Measured lengths of the Mark II trap, nominal lengths of the Mark III trap, or your own |
| Result | Weighted fit of the rate ratio against trap length, with residuals, uncertainties and a table for the systematic corrections |
| Tables | 79 columns for every event, runs and neutron counts of each series, and a summary with one row for each series, as CSV, text or Igor Pro waves |
| Deep count | Where each record went, how far the count moves with other choices, and which events need a second look |
| Plots | 37 plots that can be edited, resized and saved as PNG, SVG or PDF, and new plots from any column |
| Synthetic data | 700 runs in seven series, with the raw files of 14 of them. Download them or make them with the program, the data are the same |
| Tests | 272 tests, which include a comparison with my Igor Pro procedures |

## Start

1. Install Python 3.11, 3.12 or 3.13.
2. Download [the program with the synthetic data](https://github.com/ripan711/bl2-data-analysis-python/releases/download/v2.3/bl2-data-analysis-python-with-data.zip) and unzip it.
3. On a Mac, double-click `START_BL2.command`. On Windows, double-click `START_BL2_WINDOWS.bat`. The first start installs the packages and needs the internet. Then the dashboard opens in the browser.
4. Press **Open the example data**.

The first time, a Mac may refuse to open `START_BL2.command` because it was downloaded. Then open **System Settings > Privacy & Security**, scroll down and press **Open Anyway**. If the double-click still does not work, open a terminal in the folder and run `python3 start_bl2.py`.

**Program without the data.** Download this repository with **Code > Download ZIP**. The first page then has two buttons. **Download the synthetic data** gets the finished data. **Make the synthetic data** makes the same data from scratch in a few minutes.

## The experiment in short

BL2 aims to determine the free neutron lifetime with a precision of 2 s or better. In this experiment, a cold neutron beam passes through a segmented proton trap. Some neutrons decay inside it, and their protons stay in the trap for about 3 to 100 ms. Then the door opens, the protons fly to a silicon detector, and a digitizer records its two signals. At the same time four detectors count the alphas and tritons from a thin ⁶LiF deposit in the beam, where they are produced by the absorption of neutrons. This tells how many neutrons went through. The ratio of the proton rate to the alpha and triton rate, together with the length of the decay volume, which can be varied, gives the neutron lifetime. One of the main challenges is to count the exact number of protons from the recorded digitizer data. For details, see my thesis [here](https://ui.adsabs.harvard.edu/abs/2024PhDT........16B/abstract).

## From one waveform to a proton

Each time the trap opens, the digitizer stores 2,048 samples from the spectroscopy amplifier and 2,048 from the preamplifier. The spec amp turns a proton into a smooth peak. The preamp signal is a small step under a lot of noise.

| Spec amp | Preamp |
| --- | --- |
| [![Spec amp waveform with the maximum and the Gaussian fit](docs/images/spec_amp_waveform.png)](docs/images/spec_amp_waveform.png) | [![Preamp waveform with the two trapezoid filters](docs/images/preamp_waveform.png)](docs/images/preamp_waveform.png) |

**The maximum** of the spec amp waveform is the simplest method. Its height above the average gives the energy and its position gives the time.

**The Gaussian fit** uses the whole peak instead of one sample.

**The trapezoid filter** works on the preamp signal. A long filter turns the step into a trapezoid whose height is the energy. A short one finds the moment when the step begins. Its time is about 14 µs earlier than the maximum of the spec amp, because the amplifier needs that long to shape the pulse.

The choice in the sidebar decides which energy and time the rest of the analysis uses. All plots, counts and fits change with it. The Gaussian fit takes most of the time, so it can be left out at first and added later.

With many preamp waveforms on top of each other, the common step comes out of the noise. The light blue line is the average of 1,500 single protons.

<p align="center"><a href="docs/images/preamp_pile.png"><img src="docs/images/preamp_pile.png" width="680" alt="Many preamp waveforms of single protons on top of each other"></a></p>

## What the detector sees

The next plot shows the events of a nine-electrode series by energy and arrival time. The two side plots add up its rows and columns. The dark spot is the single protons. Two and three protons in one trap opening add their energies and make the spots to the right. The vertical band through the single protons comes from neutrons that decay in flight while the door is open.

<p align="center"><a href="docs/images/energy_time_map.png"><img src="docs/images/energy_time_map.png" width="820" alt="Arrival time against energy with the signal and background windows"></a></p>

| Arrival time | Energy |
| --- | --- |
| [![Arrival time spectrum on a log scale](docs/images/timing_spectrum.png)](docs/images/timing_spectrum.png) | [![Energy spectrum with one, two and three protons](docs/images/energy_spectrum.png)](docs/images/energy_spectrum.png) |

## Counting the protons

The signal window in this series holds 48,598 events and the background window 338. After the subtraction, 48,260 trap openings had at least one proton. Some of them had two or more, and there are two ways to include those.

The first uses Poisson statistics. With one million trap openings the correction gives **49,463 ± 232** protons. The second reads the number of protons from the pulse height. The energy spectrum is divided into bands for one, two, three and four protons, and this gives **49,467 ± 230**.

[![Energy spectrum divided into bands for one to four protons](docs/images/proton_counting.png)](docs/images/proton_counting.png)

| Protons in one opening | The three methods |
| --- | --- |
| [![Openings with one to four protons compared with Poisson statistics](docs/images/protons_per_opening.png)](docs/images/protons_per_opening.png) | [![Energy spectra of the three methods on one scale](docs/images/three_methods.png)](docs/images/three_methods.png) |

The number of openings with one, two and three protons follows the Poisson expectation. The three methods give the same spectrum with slightly different widths.

A good count should not depend on small changes of the windows. The **Stability checks** page moves the window edges and the energy cut and counts again each time. Here the count stays the same from 47 µs on.

<p align="center"><a href="docs/images/scan_window_end.png"><img src="docs/images/scan_window_end.png" width="720" alt="Proton count for different ends of the signal window"></a></p>

The **Deep count** page follows every record of the files. Each one has exactly one place, so nothing gets lost between the files and the total. The second plot repeats the count with one choice changed at a time. The gray band is the counting error, and a good count stays well inside it.

| Where every record goes | The count with one choice changed |
| --- | --- |
| [![Records in the signal window, the background window and outside](docs/images/record_places.png)](docs/images/record_places.png) | [![Change of the proton count for other windows and bands](docs/images/count_changes.png)](docs/images/count_changes.png) |

## The neutron monitor

One neutron captured in ⁶Li makes one alpha and one triton, so each detector should count the same number of both. A ratio that drifts away from one points to a threshold or noise problem. The red crosses are the runs to look at. Eight crosses among 2,800 points are what chance alone would give.

[![Alpha to triton ratio of four detectors for 700 runs](docs/images/alpha_triton.png)](docs/images/alpha_triton.png)

| Counts between the thresholds | Neutrons from alphas, tritons and both |
| --- | --- |
| [![Counts between the four thresholds of each detector](docs/images/monitor_regions.png)](docs/images/monitor_regions.png) | [![Neutron count from alphas, tritons and their sum](docs/images/neutron_ways.png)](docs/images/neutron_ways.png) |

## The neutron lifetime

A longer trap collects more protons for the same number of neutrons.

<p align="center"><a href="docs/images/spectra_by_length.png"><img src="docs/images/spectra_by_length.png" width="680" alt="Energy spectra for trap lengths from three to nine electrodes"></a></p>

The ratio of the proton rate to the alpha and triton rate rises along a straight line, and its slope gives the lifetime. The part of the trap near the two ends does not change with the length. It moves the line up and leaves the slope alone.

[![Rate ratio against trap length with a straight line fit and residuals](docs/images/lifetime_fit.png)](docs/images/lifetime_fit.png)

All three methods and both ways of counting agree.

<p align="center"><a href="docs/images/lifetime_by_method.png"><img src="docs/images/lifetime_by_method.png" width="680" alt="Lifetime from three extraction methods and two ways of counting"></a></p>

A result from real data also needs the systematic corrections of the experiment. The lifetime page has a table for them and adds them to the result. My [proton trap simulator](https://github.com/ripan711/proton-trap-simulator-python) calculates one of them, the trap nonlinearity. Its factors for each trap length, from my dissertation, can be switched on.

## Tables and plots for a paper

Every event has a row with its series, run, file and time stamps, and with everything each method found: energy, time, baseline, noise, width, fit errors, chi squared, filter crossings and the window and proton band it fell into. The **Tables** page shows the rows and saves them. The Igor Pro file loads each column as a wave, with its unit and meaning in the wave note.

[![Tables page with one row for every event](docs/images/dashboard_tables.png)](docs/images/dashboard_tables.png)

The **Plot editor** opens any plot of the program or draws a new one from the columns of a table. Titles, axes, colors and legends can be changed. Areas can be colored, and lines, arrows and text can be added. The size is set in centimeters, so the letters come out right on paper.

[![Plot editor with a colored area and a note on the energy spectrum](docs/images/dashboard_editor.png)](docs/images/dashboard_editor.png)

## Setting up the extraction

The program can scan the rise time and flat top of the trapezoid filter and show the width of the single-proton peak for each pair. The energy scale comes from the 59.54 keV line of an Am-241 source.

| Scan of the filter | Am-241 calibration |
| --- | --- |
| [![Width of the single-proton peak for different filters](docs/images/filter_scan.png)](docs/images/filter_scan.png) | [![Am-241 peak with a Gaussian fit](docs/images/am241_calibration.png)](docs/images/am241_calibration.png) |

## Your own data

[![Read files page with the folder, the file types and the choice of runs](docs/images/dashboard_files.png)](docs/images/dashboard_files.png)

Open **Read files** and choose where the data are: on this computer, on an external drive or on Google Drive. Go to the folder with the `.dat` files, or drop the files on the page. Files on Google Drive stay there and come to the computer one by one while they are read, see [Google Drive and external drives](docs/Google_Drive.md). The `_1` files are the proton files and the `_6` files the neutron files, as in my dissertation, and other endings can be chosen. For the lifetime each run needs both files, so the program reads the same number of each. Choose the series, the runs and the methods, then press **Read the files**.

The number of electrodes, the trapping time and the trap lengths are on the **Series and trap** page. A change of any window, cut, length or trapping time goes through the whole analysis at once, up to the four results at the top of each page. The program reads the files and never changes them. [Using the dashboard](docs/Dashboard.md) goes through the steps, and [Data format](docs/Data_format.md) describes the files byte by byte.

Read one folder after the other for several trap lengths. The new series are added to the ones that are already there, and each keeps its own tables. The **Summary** table has one row for each series with its files, trap length, times, windows, counts, uncertainties and ratios.

## Folders

```text
dashboard/       the pages in the browser
src/bl2proton/   reading, extraction, counting, monitor, lifetime, tables, plots
example_data/    synthetic data, made by the program
docs/            guides and images
tests/           numerical checks and tests of the dashboard
scripts/         programs that make the synthetic data and the figures
```

To make the figures of this page again, run `python scripts/make_figures.py`.

## References

1. R. Biswas, *Precise Measurement of the Free Neutron Lifetime Using an Improved In-beam Technique*, PhD dissertation, Tulane University (2024), [ProQuest No. 31555667](https://ui.adsabs.harvard.edu/abs/2024PhDT........16B/abstract).
2. J. S. Nico et al., "Measurement of the neutron lifetime by counting trapped protons in a cold neutron beam", [Phys. Rev. C 71, 055502 (2005)](https://doi.org/10.1103/PhysRevC.71.055502).
3. S. F. Hoogerheide et al., including R. Biswas, "Progress on the BL2 beam measurement of the neutron lifetime", [EPJ Web Conf. 219, 03002 (2019)](https://doi.org/10.1051/epjconf/201921903002).
4. J. P. Caylor, *The Upgraded Measurement of the Neutron Lifetime Using the In-Beam Method*, PhD dissertation, University of Tennessee, Knoxville (2022), [TRACE](https://trace.tennessee.edu/utk_graddiss/7195/).

The [Igor Pro version](https://github.com/ripan711/bl2-data-analysis-igor) of this analysis has its own package. Both give the same numbers for the same files. This is my own program and not an official release of NIST or the BL2 collaboration.

Copyright © 2024–2026 Ripan Biswas. All rights reserved. See [LICENSE](LICENSE).
