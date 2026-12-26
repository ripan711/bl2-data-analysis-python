"""Settings for reading the digitizer records and extracting energy and time."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace

import yaml

SAMPLES = 2048

SPEC = "spec"
GAUSS = "gauss"
TRAP = "trap"
METHODS = (SPEC, GAUSS, TRAP)
METHOD_NAMES = {
    SPEC: "Spec amp maximum",
    GAUSS: "Gaussian fit",
    TRAP: "Trapezoid filter",
}


@dataclass(frozen=True)
class Digitizer:
    """GaGe digitizer settings from the DAQ .ini file."""

    sample_us: float = 0.1
    trigger_sample: int = 256
    openings_per_run: int = 10_000
    spec_range_v: float = 4.0


@dataclass(frozen=True)
class SpecSettings:
    """Maximum of the spectroscopy amplifier waveform."""

    search_start: int = 0
    search_stop: int = SAMPLES
    # Samples closer than this to the maximum are left out of the average.
    exclusion: int = 360


@dataclass(frozen=True)
class GaussSettings:
    """One Gaussian on a constant baseline, fitted to the spec amp waveform."""

    # "whole" uses all 2048 samples. "peak" uses half_range on each side.
    fit_range: str = "whole"
    half_range: int = 250
    start_width: float = 90.0
    min_width: float = 20.0
    max_width: float = 400.0
    max_steps: int = 60


@dataclass(frozen=True)
class TrapSettings:
    """Recursive trapezoid filters on the preamplifier waveform."""

    baseline_start: int = 50
    baseline_stop: int = 400
    decay: float = 700.0
    energy_rise: int = 140
    energy_top: int = 80
    time_rise: int = 60
    time_top: int = 0
    crossing: float = 0.70
    # "step" gives the start of the preamp pulse, "maximum" the filter peak.
    time_reference: str = "step"


@dataclass(frozen=True)
class Settings:
    digitizer: Digitizer = field(default_factory=Digitizer)
    spec: SpecSettings = field(default_factory=SpecSettings)
    gauss: GaussSettings = field(default_factory=GaussSettings)
    trap: TrapSettings = field(default_factory=TrapSettings)

    def check(self) -> None:
        """Raise ValueError with a readable message if a setting makes no sense."""
        d, s, g, t = self.digitizer, self.spec, self.gauss, self.trap
        if d.sample_us <= 0 or d.spec_range_v <= 0:
            raise ValueError("The sample interval and the digitizer range must be positive.")
        if not 0 <= d.trigger_sample < SAMPLES:
            raise ValueError("The trigger sample must lie between 0 and 2047.")
        if d.openings_per_run < 1:
            raise ValueError("A run needs at least one trap opening.")
        _window(s.search_start, s.search_stop, "spec amp search range")
        if not 0 <= s.exclusion < SAMPLES // 2:
            raise ValueError("The peak exclusion must lie between 0 and 1023 samples.")
        if g.fit_range not in ("whole", "peak"):
            raise ValueError("The Gaussian fit range must be 'whole' or 'peak'.")
        if not 0 < g.min_width <= g.start_width <= g.max_width:
            raise ValueError("The starting Gaussian width must lie between its two limits.")
        if g.fit_range == "peak" and g.half_range < 20:
            raise ValueError("Use at least 20 samples on each side of the peak for the Gaussian.")
        if g.max_steps < 5:
            raise ValueError("Allow at least 5 steps for the Gaussian fit.")
        _window(t.baseline_start, t.baseline_stop, "preamp baseline range")
        if t.decay <= 0:
            raise ValueError("The preamp decay time must be positive.")
        for name, rise, top in (
            ("energy", t.energy_rise, t.energy_top),
            ("time", t.time_rise, t.time_top),
        ):
            if rise < 2 or top < 0 or 2 * rise + top >= SAMPLES:
                raise ValueError(f"The {name} filter does not fit inside the waveform.")
        if not 0 < t.crossing < 1:
            raise ValueError("The crossing level must lie between 0 and 1.")
        if t.time_reference not in ("step", "maximum"):
            raise ValueError("The trapezoid time must be the 'step' or the 'maximum'.")

    def to_yaml(self) -> str:
        return yaml.safe_dump(asdict(self), sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> Settings:
        data = yaml.safe_load(text) or {}
        parts = {
            "digitizer": Digitizer,
            "spec": SpecSettings,
            "gauss": GaussSettings,
            "trap": TrapSettings,
        }
        unknown = set(data) - set(parts)
        if unknown:
            raise ValueError(f"Unknown settings: {', '.join(sorted(unknown))}")
        made = {}
        for name, kind in parts.items():
            values = data.get(name) or {}
            allowed = {f.name for f in fields(kind)}
            extra = set(values) - allowed
            if extra:
                raise ValueError(f"Unknown {name} settings: {', '.join(sorted(extra))}")
            made[name] = kind(**values)
        settings = cls(**made)
        settings.check()
        return settings

    def with_part(self, name: str, **changes) -> Settings:
        """Return a copy with some values of one part changed."""
        return replace(self, **{name: replace(getattr(self, name), **changes)})


def _window(start: int, stop: int, name: str) -> None:
    if not 0 <= start < stop <= SAMPLES:
        raise ValueError(f"The {name} must satisfy 0 ≤ start < stop ≤ {SAMPLES}.")
