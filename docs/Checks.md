# Checks

Run all of them with

```text
pytest
```

## Against my Igor Pro version

The three artificial series of the Igor Pro version are in `tests/igor_examples.zip`. The Python program must give the same numbers from the same files.

| Series | Electrodes | Signal | Background | Poisson corrected | Direct |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 9001 | 3 | 120 | 20 | 100.503 | 111 |
| 9002 | 5 | 206 | 20 | 187.752 | 203 |
| 9003 | 8 | 306 | 20 | 288.065 | 312 |

The fits agree as well, 811.538 ± 93.202 s for the corrected timing count and 758.103 ± 91.174 s for the direct count. These are test values from a few artificial events.

## Against other calculations

- The Gaussian fit agrees with `scipy.optimize.curve_fit` for the four parameters and their errors.
- The trapezoid filter agrees with the recursion written as a plain loop and with a convolution.
- A clean step gives back its position exactly and its height within 0.2 %.
- The line fit agrees with `numpy.polyfit`.
- The Igor Pro text files are read back and compared with the table, including empty values and text with quotes.
- An image saved at 8.6 cm and 300 dots per inch has the right number of pixels.

## Against the number of protons put in

I made 3,000,000 trap openings with three electrodes and 1,500,000 with nine and compared the count with the number of trapped protons in the generator.

| Method | 3 electrodes | 9 electrodes |
| --- | ---: | ---: |
| Spec amp maximum | 0.9997 | 1.0002 |
| Gaussian fit | 0.9993 | 1.0000 |
| Trapezoid filter | 0.9996 | 1.0000 |

The table gives the Poisson corrected count divided by the true number. The direct counts lie between 0.9986 and 0.9999.

The example data have 100 runs for each of seven trap lengths and a lifetime of 887.7 s in the generator. The three methods give 888.4, 888.3 and 888.0 s with an error of 6.8 s for the corrected timing count.

These checks show that the program finds what was put into the files. The generator is simpler than the experiment. Its shaping, noise and arrival times are close to the figures in my dissertation, but it has no backscattering, no trap nonlinearity and no drifts of the electronics.

## The dashboard

`tests/test_dashboard.py` opens every page and presses the controls. It checks that the plots change their titles, units and numbers with each choice, and that the same result appears on all pages. It also reads files with one or two methods, only protons, only neutrons, unusual file endings and runs with a missing file.
