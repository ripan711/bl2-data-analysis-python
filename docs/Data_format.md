# Data format

The data acquisition writes several files for each run. A name such as `s_0900_r_000017_1.dat` holds the series number, the run number and the file type. All numbers in the files are little-endian.

| Ending | Contents | Used here |
| --- | --- | --- |
| `_1.dat` | Proton waveforms above the DAQ threshold | Proton file |
| `_4.dat` | Pressures, high voltage and cryogen levels | Shown on the Neutron monitor page |
| `_5.dat` | Proton waveforms of every trap opening | Proton file, if chosen |
| `_6.dat` | Counts of the neutron monitor | Neutron file |
| `_7.dat` | DAQ gate trace | Listed only |

## Proton files, `_1` and `_5`

The digitizer records two channels each time the trap opens. One is the spectroscopy amplifier, called spec amp here, and the other is the preamplifier.

| Part of the record | Type | Bytes |
| --- | --- | ---: |
| Time stamp of the spec amp waveform | float64 | 8 |
| Spec amp waveform, 2,048 samples | int16 | 4,096 |
| Time stamp of the preamp waveform | float64 | 8 |
| Preamp waveform, 2,048 samples | int16 | 4,096 |
| **One trap opening** | | **8,208** |

The records follow each other without a file header, so the file size divided by 8,208 gives the number of records. One sample lasts 0.1 µs and a waveform lasts 204.8 µs. The trigger is at sample 256. The time after the trigger is

```text
t = (sample − 256) × 0.1 µs
```

A normal run has 10,000 trap openings. The `_5` file then has 10,000 records and a size of 82,080,000 bytes. The `_1` file has only the few hundred records that passed the threshold. Both files hold the same protons, so only one of them may be counted.

The digitizer value becomes a voltage with

```text
V = (ADC + 16) × range / 65536
```

The range of the spec amp channel is 4 V in the older runs and 10 V in the newer ones.

## Neutron monitor files, `_6`

The file holds 22 channels of int32 values. All openings of channel 1 come first, then all openings of channel 2, and so on. Each value is a running count, so the last value of a channel is the total for the run. A run of 10,000 openings has a file of 880,000 bytes.

The first 16 channels belong to the four detectors, with four thresholds each:

| Count | Pulses above |
| --- | --- |
| c1 | the lowest threshold, in the noise below the alphas |
| c2 | the threshold just below the alpha peak |
| c3 | the threshold between the alpha and triton peaks |
| c4 | the threshold above the triton peak |

The program does not use the other six channels.

## Monitoring files, `_4`

Each record has a Unix time as int32 and ten float64 readings, 84 bytes in total.

## series.csv

The binary files do not say how many electrodes were grounded or how long the trap was closed. Put a small text file named `series.csv` in the data folder and the program fills in the table by itself:

```text
series,electrodes,trap_ms
901,3,10
902,9,10
```

More columns are possible. The names are the same as in the table on the Series and trap page.

| Column | Meaning |
| --- | --- |
| `first_electrode` | First central electrode, when it is not the one behind the door |
| `length_cm` | Your own trap length |
| `factor` | Your own factor for the proton to neutron ratio |
| `setting` | Value of a tested setting, such as the mirror voltage |
| `note` | Any text |

## Saved analysis

| File | Contents |
| --- | --- |
| `events/series_N.parquet` | Every event of series N with all extracted values |
| `events_N.csv`, `.txt`, `.itx` | The same with energies in keV, windows and proton numbers, if chosen |
| `runs_N.csv`, `neutrons_N.csv` | The runs of series N and its neutron counts |
| `summary.csv` | One row for each series with the chosen method |
| `runs.csv` | All runs, for opening the analysis again |
| `monitor.csv` | Counts of each detector and run |
| `series.csv` | The table typed on the Series and trap page |
| `series_summary.csv` | Every series with every method: files, times, windows, counts, peaks, monitor and ratios of each series |
| `trap.json` | Trap, lengths and the nonlinearity switch |
| `settings.yaml` | Settings of the extraction |
