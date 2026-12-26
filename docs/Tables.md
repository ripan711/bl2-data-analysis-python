# Tables

The Tables page has six tables. Events, runs and neutron counts belong to one series. Series, file name, file size and number of events come first. The summary has one row for each series, **Every method** has the results of the three methods side by side, and the last table has the lifetimes. In an Igor Pro file every column is a wave, and in a CSV file the first line holds the names.

## Summary of the series

One row for each series, with the method that is chosen at the time.

| Column | Unit | Meaning |
| --- | --- | --- |
| `series` |  | Series number |
| `proton_files`, `neutron_files` |  | Number of files |
| `proton_files_mb`, `neutron_files_mb` | MB | Size of these files together, 1 MB = 10⁶ bytes |
| `events` |  | Events in all proton files |
| `use` |  | The series is part of the lifetime fit |
| `runs_counted` |  | Runs in the count |
| `openings` |  | Trap openings in these runs |
| `grounded_electrodes` |  | Central electrodes of the trap, which are at ground |
| `trap_length_cm` | cm | Length of the central part with its spacers |
| `trap_time_ms` | ms | Trapping time of one opening |
| `total_trap_time_s` | s | Trapping time of all openings, with the extra time of the Lifetime page |
| `neutron_time_s` | s | The same for the neutron monitor |
| `method` |  | Where energy and time come from |
| `signal_from_us`, `signal_to_us` | µs | Signal window |
| `background_from_us`, `background_to_us` | µs | Background window |
| `both_ends_count` |  | The last sample of a window counts as well |
| `energy_cut_low_kev`, `energy_cut_high_kev` | keV | Energy cut, empty without one |
| `signal_counts`, `background_counts` |  | Events in the two windows |
| `protons_net` |  | Openings with protons after background subtraction |
| `protons_poisson` |  | Protons from the timing spectrum with the Poisson correction |
| `protons_direct` |  | Protons counted in the energy peaks |
| `protons_per_opening` |  | Average number of protons in one opening |
| `alphas_tritons` |  | Alphas and tritons of the four detectors, background subtracted |
| `ratio_net`, `ratio_poisson`, `ratio_direct` |  | Proton rate divided by the alpha and triton rate |
| `peak_kev`, `peak_sigma_kev` | keV | Position and σ of the single-proton peak |
| `remark` |  | Reason why a series cannot be used |

A column that ends with `_sd` is the uncertainty of the one before it.

## Events

Samples count from 0, the first sample of the waveform. The trigger is at sample 256. The unit a.u. is one count of the digitizer. Empty values are `NaN`.

### Every event

| Column | Unit | Meaning |
| --- | --- | --- |
| `series` |  | Series number |
| `proton_file` |  | Name of the proton file |
| `proton_file_mb` | MB | Size of that file, 1 MB = 10⁶ bytes |
| `events_in_file` |  | Number of events in that file |
| `run` |  | Run number |
| `row` |  | Position of the event in its file, from 0 |
| `opening` |  | Trap opening, from 1. Only for files with every opening |
| `stamp` |  | Time stamp of the spec amp waveform, as written by the DAQ |
| `preamp_stamp` |  | Time stamp of the preamp waveform |
| `spec_rail` |  | Spec amp waveform reaches the end of the digitizer range |
| `preamp_rail` |  | Preamp waveform reaches the end of the digitizer range |

### Spec amp maximum

| Column | Unit | Meaning |
| --- | --- | --- |
| `spec_energy` | a.u. | Maximum minus the average without the peak |
| `spec_energy_v` | V | The same height in volts |
| `spec_energy_kev` | keV | Proton energy |
| `spec_time` | sample | Sample of the maximum, from 0 |
| `spec_time_us` | us | Arrival time after the trigger |
| `spec_window` |  | Time window: signal, background, both (shared sample) or none |
| `spec_protons` |  | Proton band of the energy, 0 when outside all bands |
| `spec_peak` | a.u. | Largest sample before background subtraction |
| `spec_baseline` | a.u. | Average of the samples away from the peak |
| `spec_noise` | a.u. | RMS of these samples about their average |
| `spec_snr` |  | Energy divided by the noise |
| `spec_fwhm` | sample | Full width of the pulse at half height |
| `spec_edge` |  | Maximum lies at the edge of the search range |

### Gaussian fit

| Column | Unit | Meaning |
| --- | --- | --- |
| `gauss_energy` | a.u. | Height A of the fitted Gaussian |
| `gauss_energy_sd` | a.u. | Its uncertainty |
| `gauss_energy_v` | V | The same height in volts |
| `gauss_energy_kev` | keV | Proton energy |
| `gauss_time` | sample | Center x0 of the fitted Gaussian |
| `gauss_time_sd` | sample | Its uncertainty |
| `gauss_time_us` | us | Arrival time after the trigger |
| `gauss_window` |  | Time window: signal, background, both (shared sample) or none |
| `gauss_protons` |  | Proton band of the energy, 0 when outside all bands |
| `gauss_width` | sample | Width w, equal to the square root of 2 times sigma |
| `gauss_width_sd` | sample | Its uncertainty |
| `gauss_fwhm` | sample | Full width at half maximum |
| `gauss_area` | a.u. sample | Area under the Gaussian |
| `gauss_baseline` | a.u. | Baseline y0 of the fit |
| `gauss_baseline_sd` | a.u. | Its uncertainty |
| `gauss_rmse` | a.u. | RMS distance between the samples and the fit |
| `gauss_r2` |  | Coefficient of determination of the fit |
| `gauss_chi2_dof` |  | Chi squared per degree of freedom, with the spec amp noise |
| `gauss_cov_y0_a` | a.u.^2 | Covariance of y0 and A |
| `gauss_cov_y0_x0` | a.u. sample | Covariance of y0 and x0 |
| `gauss_cov_y0_w` | a.u. sample | Covariance of y0 and w |
| `gauss_cov_a_x0` | a.u. sample | Covariance of A and x0 |
| `gauss_cov_a_w` | a.u. sample | Covariance of A and w |
| `gauss_cov_x0_w` | sample^2 | Covariance of x0 and w |
| `gauss_steps` |  | Steps that the fit needed |
| `gauss_ok` |  | The fit converged to a peak inside the waveform |

### Trapezoid filter

| Column | Unit | Meaning |
| --- | --- | --- |
| `trap_energy` | a.u. | Energy filter halfway between its two crossings |
| `trap_energy_v` | V | The same height in volts of the preamp channel |
| `trap_energy_kev` | keV | Proton energy |
| `trap_time` | sample | Start of the preamp step, or the filter maximum if chosen |
| `trap_time_us` | us | Arrival time after the trigger |
| `trap_window` |  | Time window: signal, background, both (shared sample) or none |
| `trap_protons` |  | Proton band of the energy, 0 when outside all bands |
| `trap_time_maximum` | sample | Maximum of the time filter |
| `trap_time_height` | a.u. | Height of the time filter |
| `trap_maximum` | a.u. | Largest value of the energy filter |
| `trap_maximum_sample` | sample | Where the energy filter is largest |
| `trap_level` | a.u. | Crossing level, 70 % of the maximum in the standard settings |
| `trap_first` | sample | Crossing before the maximum |
| `trap_last` | sample | Crossing after the maximum |
| `trap_first_exact` | sample | First crossing between two samples |
| `trap_last_exact` | sample | Second crossing between two samples |
| `trap_middle` | sample | Point where the energy is read |
| `trap_complete` |  | Both crossings lie inside the waveform |
| `trap_baseline` | a.u. | Average of the preamp waveform before the pulse |
| `trap_noise` | a.u. | RMS of the preamp waveform in the baseline range |
| `trap_filter_noise` | a.u. | RMS of the energy filter in the baseline range |
| `trap_snr` |  | Energy divided by the noise of the energy filter |
| `trap_drift` | a.u./sample | Slope of the preamp baseline |
| `trap_rising` |  | Slope of the rising leg, 1 for a clean pulse |
| `trap_falling` |  | Slope of the falling leg, -1 for a clean pulse |
| `trap_flat` |  | Slope of the flat top, 0 for a clean pulse |
| `trap_undershoot` | a.u. | Lowest value of the energy filter after the pulse |
| `trap_pulses` |  | Separate steps seen by the time filter |
| `trap_gap` | sample | Time between the first two separate steps |
