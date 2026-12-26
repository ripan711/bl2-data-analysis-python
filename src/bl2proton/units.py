"""Axis units. All stored values stay in digitizer counts and samples."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .settings import Digitizer

MICRO, BIN, SAMPLE = "us", "bin", "sample"
KEV, COUNTS = "kev", "au"


@dataclass(frozen=True)
class TimeUnit:
    kind: str = MICRO
    trigger: int = 256
    sample_us: float = 0.1

    @classmethod
    def of(cls, kind: str, digitizer: Digitizer) -> TimeUnit:
        return cls(kind, digitizer.trigger_sample, digitizer.sample_us)

    @property
    def step(self) -> float:
        """Length of one sample in this unit."""
        return self.sample_us if self.kind == MICRO else 1.0

    def show(self, sample):
        """Sample number to axis value."""
        value = np.asarray(sample, dtype=float)
        if self.kind == MICRO:
            value = (value - self.trigger) * self.sample_us
        elif self.kind == BIN:
            value = value - self.trigger
        return value if value.ndim else float(value)

    def sample(self, value: float) -> float:
        """Axis value to sample number."""
        if self.kind == MICRO:
            return round(value / self.sample_us + self.trigger, 6)
        return value + self.trigger if self.kind == BIN else value

    @property
    def label(self) -> str:
        return {
            MICRO: "Time after the trigger (µs)",
            BIN: f"Time bin after the trigger (each bin = {self.sample_us:g} µs)",
            SAMPLE: f"Sample number (each sample = {self.sample_us:g} µs)",
        }[self.kind]

    @property
    def short(self) -> str:
        return {MICRO: "µs", BIN: "bin", SAMPLE: "sample"}[self.kind]

    def text(self, sample: float) -> str:
        value = self.show(sample)
        if self.kind == MICRO:
            return f"{value:.2f} µs"
        return f"{self.short} {value:.1f}"


@dataclass(frozen=True)
class EnergyUnit:
    kind: str = KEV
    factor: float = 1.0  # keV for one digitizer count

    @property
    def scale(self) -> float:
        return self.factor if self.kind == KEV else 1.0

    def show(self, counts):
        value = np.asarray(counts, dtype=float) * self.scale
        return value if value.ndim else float(value)

    def counts(self, value: float) -> float:
        return value / self.scale

    @property
    def label(self) -> str:
        return "Proton energy (keV)" if self.kind == KEV else "Proton energy (arbitrary unit)"

    @property
    def short(self) -> str:
        return "keV" if self.kind == KEV else "a.u."

    def text(self, counts: float) -> str:
        value = self.show(counts)
        return f"{value:.2f} keV" if self.kind == KEV else f"{value:.0f} a.u."
