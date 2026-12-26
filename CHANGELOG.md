# Changes

## 2.3.0

- Reading a new folder keeps the series that are already there. Each series has its own tables and
  files for events, runs and neutron counts.
- New summary table with one row for each series: files, trap, times, windows, counts of both
  windows, protons, neutrons and ratios with their uncertainties.
- Series, file name, file size and number of events are the first columns of every table.
- The first and the last sample of both windows count, as in the standard analysis. A sample that
  the two windows share counts in both. Analyses saved with an older version change to this rule
  when they are opened. The totals move by a few protons.
- The energy and time map can be shown with both spectra or alone.
- A series that is switched off for the fit keeps its numbers in the summary.
- New drawing of the trap with the door, the grounded electrodes and the mirror of each series. The
  list of runs shows one series at a time.
- The program makes its synthetic data itself: 700 runs in the folder example_data, the same on
  every computer. The finished data can be downloaded too. Both buttons are on the first page.
- An online version, `dashboard/online.py`, which shows only the synthetic data. Its visitors share
  one copy of the events, because the server has little memory.
- For the Mark III trap, own electrode sizes are used for all lengths that are not measured.

## 2.2.0

- Reading: data on this computer, on an external drive or on Google Drive, with a folder list on
  the page. A file that arrives late is waited for, and its last byte is checked.
- A damaged run is left out and listed with the reason. It no longer stops the whole reading.
- The two proton counts, the neutrons and the lifetime are at the top of every page and follow each
  choice.
- New page for the deep count: where every record goes, the count with one choice changed, events
  that need a second look, agreement of two methods, pulses outside of the arrival peak.
- The Waveforms page lists every extracted value of the event, with units and meaning.
- A saved analysis brings back all choices: windows, cuts, bands, scales, monitor values,
  corrections, plot changes and runs that are off. The choices can be used for other series.
- Changed settings repeat only the methods that depend on them. The trigger sample, the sample
  interval, the digitizer range and the number of openings need no new extraction.
- Typed band edges stay in keV when the calibration changes.
- When the last samples count too and the two windows touch, the sample that they share belongs to
  the signal window only. Before, it counted in both.

## 2.1.0

- Reading: any choice of series and runs, dropped files, other file types, protons only or neutrons
  only. With both, each run needs a proton file and a neutron file.
- Any one, two or three of the methods can be used. The others can be added later.
- New page for the trap: electrodes, trapping times, electrode and spacer lengths for the Mark II
  trap, the Mark III trap or another one. The Mark II trap now uses its measured lengths.
- All extracted values of every event are kept. New tables for events, runs, neutron counts and
  series, saved as CSV, text or Igor Pro waves. A summary of each series is saved after reading.
- New plot editor for every plot, and new plots from any column of a table.
- New plots: waveforms on top of each other, pulse shape, proton peaks, stability of the count, run
  by run checks, thresholds, three neutron counts, rate inside a run, proton against neutron rate.
- The energy and time map is larger, with both spectra along its sides.
- Trap nonlinearity factors and a table for systematic corrections.
- New example data, made with the measured lengths of the Mark II trap.

## 2.0.0

- The analysis now goes all the way from the waveform files to the neutron lifetime. I added the
  neutron monitor files, the Poisson correction, the rate ratio and the fit against trap length.
- One choice in the sidebar sets the source of the energy and time for every plot, count and fit:
  the spec amp maximum, the Gaussian fit or the trapezoid filter.
- Each method has its own time windows. The trapezoid filter gives the start of the preamp step,
  about 14 µs before the maximum of the spec amp pulse.
- The baseline of the spec amp method leaves out 360 samples on each side of the peak, as in my
  Igor procedures. Before, it left out 150 and part of the pulse stayed in the average.
- The trapezoid filter starts at the first sample of the record.
- All three methods work on many waveforms at once. A run of 500 events takes about half a second.
- New plots, in the style of the figures in my dissertation, with export to PNG, SVG and PDF.
- New example data with 700 artificial runs.
- The counts and lifetimes agree with my Igor Pro version for its example files.
- The classification models of version 1 are gone. This version is a data analysis program only.

## 1.10.7

- Last version with the classification models.
