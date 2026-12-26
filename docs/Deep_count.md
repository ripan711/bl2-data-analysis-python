# The deep count

The lifetime needs two totals, the protons and the neutrons. This page explains how the records in the files add up to them.

## Where a record goes

Each record of a run in use has exactly one place:

| Place | Meaning |
| --- | --- |
| 1, 2, 3 ... protons in the signal window | The energy lies in one of the proton bands |
| Signal window, below the lowest band | Mostly electronic noise |
| Signal window, above the last band | High-energy particles |
| Signal window, taken out by the energy cut | Only with an energy cut |
| Background window only | Used for the subtraction |
| Before, between or after the windows | Not used in the count |
| No pulse found | The method has no result for this record |

The places must add up to the number of records in the files. The program checks this each time and stops with a message if one record is missing.

## From the records to the protons

Each event has two weights. The sum of the first is the number of openings with protons, background subtracted. The sum of the second is the direct count. In the signal window an event with two protons has the weights 1 and 2. In the background window the weights are negative and include the ratio of the window lengths.

The timing count then gets the Poisson correction. The direct count does not need it. The two use the same events, so their difference has a much smaller error than either count, and the page shows it with the correct one.

## One other choice

**One choice changed** repeats the count with

- the start and the end of the signal window moved,
- a longer background window, and the background taken from before the signal,
- other lower edges for the first band, bands from the peak of all series, fixed bands in keV and the bands of 2023,
- the other rule for the last sample of a window,
- an energy cut at the lowest or highest band edge.

`√|σ² − σ0²|` is the error of each change. A change of several times this error means that the count depends on the choice, and it is worth finding out why. A window that starts too late, for example, loses protons in every method.

The **Stability checks** page moves one edge in small steps.

## Events that need a second look

| Line | What it can mean |
| --- | --- |
| Spec amp or preamp at the end of the range | A pulse larger than the digitizer can hold. Its energy is a lower limit |
| Two or more preamp steps | Two protons with a visible time between them |
| Two or more steps, one proton | One of the two pulses may be noise, or the second one lies outside the pulse of the first |
| One step, two or more protons | Two protons too close to separate in time |
| Trapezoid is not complete | The pulse is too close to the end of the waveform |
| Gaussian fit without a result | The waveform has no clear peak |
| Methods see different numbers | The energy lies close to a band edge |

The event menu of the **Waveforms** page can show the ones over the digitizer range and the ones without a result, one by one.

## Protons outside of the window

The plot **Pulses outside of the arrival peak** gives the rate of pulses before and after the signal. Pulses with the energy of a proton that arrive at any time come from neutrons that decay in flight while the door is open. The background subtraction removes them. The early window can be moved on the page and is used only here.
