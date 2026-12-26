"""Lengths of the two proton traps.

The Mark II lengths come from Table I of Nico et al., Phys. Rev. C 71, 055502
(2005). The nominal lengths of both traps are in Table 4.2 of my dissertation.
The measured lengths of the Mark III trap are blinded, so only its nominal
lengths are here.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

_MARK_II_ELECTRODES = (
    18.600, 18.479, 18.646, 18.591, 18.759, 18.573, 18.481, 18.550,
    18.600, 18.599, 18.576, 18.562, 18.593, 18.558, 18.586, 18.600,
)
_MARK_II_SPACERS = (
    3.000, 3.005, 2.951, 3.014, 2.997, 3.002, 3.008, 3.003,
    3.019, 3.002, 3.001, 2.998, 3.005, 2.929, 3.002,
)


@dataclass(frozen=True)
class Trap:
    name: str
    electrode_mm: float
    spacer_mm: float
    electrodes: int
    door: int  # electrodes in the door, and the same number in the mirror
    measured: bool

    @property
    def largest(self) -> int:
        """Largest number of central electrodes."""
        return self.electrodes - 2 * self.door

    def table(self) -> pd.DataFrame:
        """Length of each electrode and of the spacer behind it."""
        count = self.electrodes
        if self.measured:
            electrode, spacer = list(_MARK_II_ELECTRODES), [*_MARK_II_SPACERS, 0.0]
        else:
            electrode = [self.electrode_mm] * count
            spacer = [self.spacer_mm] * (count - 1) + [0.0]
        return pd.DataFrame(
            {"electrode": range(1, count + 1), "electrode_mm": electrode, "spacer_mm": spacer}
        )


MARK_II = Trap("Mark II", 18.6, 3.0, 16, 3, True)
MARK_III = Trap("Mark III", 26.6, 4.8, 12, 2, False)
TRAPS = {t.name: t for t in (MARK_II, MARK_III)}


def average_length_cm(count: float, electrode_mm: float, spacer_mm: float) -> float:
    """Number of central electrodes times one electrode and one spacer."""
    if electrode_mm <= 0 or spacer_mm < 0:
        raise ValueError("The electrode length must be positive and the spacer not negative.")
    return count * (electrode_mm + spacer_mm) / 10


def measured_length_cm(table: pd.DataFrame, count: int, first: int) -> float:
    """Sum of the central electrodes and their spacers from a length table.

    first is the number of the first central electrode, counted from upstream.
    """
    rows = table[(table["electrode"] >= first) & (table["electrode"] < first + count)]
    if count < 1 or len(rows) != count:
        raise ValueError(
            f"The length table has no electrodes {first} to {first + count - 1}."
        )
    return float(rows["electrode_mm"].sum() + rows["spacer_mm"].sum()) / 10


# Tables 5.3 and 5.4 of my dissertation: factor and statistical uncertainty for
# each number of central electrodes. The proton to neutron ratio is multiplied
# by the factor, which is the same as dividing the inverse ratio by it.
NONLINEARITY = {
    "Mark II": {
        3: (1.015366, 0.000174), 4: (1.013201, 0.000178), 5: (1.011356, 0.000181),
        6: (1.009582, 0.000184), 7: (1.008389, 0.000188), 8: (1.007388, 0.000191),
        9: (1.005114, 0.000194), 10: (1.012312, 0.000199),
    },
    "Mark III": {
        2: (1.025863, 0.000176), 3: (1.018887, 0.000180), 4: (1.014843, 0.000185),
        5: (1.012441, 0.000190), 6: (1.010301, 0.000194), 7: (1.008949, 0.000199),
        8: (1.005354, 0.000203),
    },
}
