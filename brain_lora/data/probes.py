"""Input and label helpers for OASIS and ADNI probes."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def subject_slice_paths(root: str | Path, subject: str, num_slices: int = 0) -> list[Path]:
    paths = sorted((Path(root) / subject / "ses_1" / "t1").glob("slice_*.npz"))
    if num_slices and len(paths) > num_slices:
        start = (len(paths) - num_slices) // 2
        paths = paths[start : start + num_slices]
    return paths


def load_slice(path: str | Path) -> np.ndarray:
    with np.load(path) as archive:
        if "arr" not in archive:
            raise KeyError(f"Probe slice archive has no 'arr' key: {path}")
        return archive["arr"].astype(np.float32)


def load_labels(path: str | Path) -> dict[str, str]:
    with Path(path).open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"participant_id", "group"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Label TSV requires participant_id and group columns.")
        return {row["participant_id"]: row["group"].strip() for row in reader}

