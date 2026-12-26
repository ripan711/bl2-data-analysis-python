"""The synthetic data that the program makes for trying it out.

100 runs for each of seven trap lengths are written in the format of the
experiment and extracted with all three methods. The waveform files of all 700
runs would take 2.5 GB, so only the first two runs of each trap length are kept.
The random seed is fixed, so every computer makes the same data.

The finished data are also in the releases of the repository, as one zip file.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .io import scan_folder
from .process import read_measurement, save_analysis
from .settings import Settings
from .synthetic import Truth, write_am241, write_run

ELECTRODES = (3, 4, 5, 6, 7, 8, 9)
FIRST_SERIES, RUNS, KEPT, SEED = 9101, 100, 2, 2024
RELEASE = ("https://github.com/ripan711/bl2-data-analysis-python/releases/download/v2.3/"
           "example_data.zip")
SHA256 = "fc68ad0253433b9734f93962020fc74b80ad8807d83dd941e30181c2565f2aef"


def download_example(
    target: str | Path,
    progress: Callable[[float, str], None] | None = None,
    address: str = RELEASE,
    sha256: str = SHA256,
) -> None:
    """Get the finished synthetic data from the release page and put them in target."""
    target = Path(target).resolve()
    part = target.with_name(target.name + "_in_work")
    shutil.rmtree(part, ignore_errors=True)
    part.mkdir(parents=True)
    try:
        packed, check, done = part / "data.zip", hashlib.sha256(), 0
        with requests.get(address, stream=True, timeout=30) as answer, packed.open("wb") as file:
            answer.raise_for_status()
            size = int(answer.headers.get("Content-Length") or 0)
            for block in answer.iter_content(1 << 20):
                file.write(block)
                check.update(block)
                done += len(block)
                if progress and size:
                    progress(min(done / size, 1.0), f"{done / 1e6:.0f} of {size / 1e6:.0f} MB")
        if check.hexdigest() != sha256:
            raise ValueError("The downloaded file is not complete. Please try again.")
        with zipfile.ZipFile(packed) as archive:
            archive.extractall(part)
        shutil.rmtree(target, ignore_errors=True)
        (part / "example_data").rename(target)
    finally:
        shutil.rmtree(part, ignore_errors=True)


def _extract(folder: Path, target: Path, kept: int):
    """Read one series, keep its first runs and delete the other files."""
    files = scan_folder(folder)
    tables = read_measurement(files, Settings())
    first = files[files.groupby("type")["run"].rank() <= kept]
    place = target / "files" / folder.name
    place.mkdir(parents=True, exist_ok=True)
    for path in first["path"]:
        shutil.move(str(path), place / Path(path).name)
    shutil.rmtree(folder)
    return tables


def make_example(
    target: str | Path,
    runs: int = RUNS,
    kept: int = KEPT,
    openings: int = 10_000,
    progress: Callable[[int, int, str], None] | None = None,
) -> None:
    """Make the synthetic data in the folder target. An old folder is replaced at the end."""
    target = Path(target).resolve()
    part = target.with_name(target.name + "_in_work")
    shutil.rmtree(part, ignore_errors=True)
    raw = part / "raw"
    truth, rng = Truth(), np.random.default_rng(SEED)
    total = len(ELECTRODES) * runs
    order = rng.permutation(total)
    numbers = np.empty(total, dtype=int)
    numbers[order] = np.arange(1, total + 1)
    steps, done = 2 * total, 0

    def tell(more: int, text: str) -> None:
        nonlocal done
        done += more
        if progress:
            progress(done, steps, text)

    workers = max(1, min(4, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        waiting, finished = {}, set()

        def collect() -> None:
            for number, job in waiting.items():
                if number not in finished and job.done():
                    job.result()
                    finished.add(number)
                    tell(runs, f"Series {number} extracted")

        for i, electrodes in enumerate(ELECTRODES):
            series = FIRST_SERIES + i
            while len(waiting) - len(finished) > workers:  # keeps the disk space small
                wait([j for n, j in waiting.items() if n not in finished],
                     return_when=FIRST_COMPLETED)
                collect()
            for run in numbers[i * runs:(i + 1) * runs]:
                write_run(raw / f"{series}", rng, series, int(run), electrodes, openings, truth)
                tell(1, f"Writing series {series}")
                collect()
            waiting[series] = pool.submit(_extract, raw / f"{series}", part, kept)
        results = []
        for number, job in waiting.items():
            results.append(job.result())
            if number not in finished:
                finished.add(number)
                tell(runs, f"Series {number} extracted")

    events, table, monitor = (pd.concat(t, ignore_index=True) for t in zip(*results, strict=True))
    for column in ("path", "neutron_path"):
        table[column] = [f"files/{Path(p).parent.name}/{Path(p).name}" for p in table[column]]
    series = pd.DataFrame({"series": [FIRST_SERIES + i for i in range(len(ELECTRODES))],
                           "electrodes": ELECTRODES, "trap_ms": truth.trap_ms})
    series.to_csv(part / "files" / "series.csv", index=False)
    write_am241(part / "files" / "am241_example.csv", rng)
    source = {"lifetime_s": truth.lifetime_s, "end_length_cm": truth.end_length_cm,
              "seed": SEED, "runs_per_series": runs}
    (part / "files" / "generator.json").write_text(json.dumps(source, indent=2) + "\n",
                                                   encoding="utf-8")
    save_analysis(part / "analysis",
                  {"events": events, "runs": table, "series": series, "monitor": monitor,
                   "truth": pd.DataFrame([source])}, Settings(), small=True)
    (part / "README.md").write_text(
        "# Synthetic data\n\n"
        "These data were made by the program. They are not measurements from the experiment.\n\n"
        f"There are {runs} runs for each trap length from 3 to 9 electrodes. Each run has "
        f"{openings:,} trap openings and a trapping time of {truth.trap_ms:g} ms.\n\n"
        f"- `analysis` holds the energy and time of every event in all {total} runs.\n"
        f"- `files` holds the waveform and neutron monitor files of the first {kept} runs of each "
        "trap length, in the format of the experiment.\n\n"
        f"The neutron lifetime put in is {truth.lifetime_s} s, with an extra trap length of "
        f"{truth.end_length_cm} cm for the two end regions.\n", encoding="utf-8")
    shutil.rmtree(raw, ignore_errors=True)
    shutil.rmtree(target, ignore_errors=True)
    part.rename(target)
