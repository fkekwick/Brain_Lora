"""Slice-level BraTS data with patient-preserving indices."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

MODALITIES = ("t1n", "t1c", "t2w", "t2f")


def list_patients(root: str | Path) -> list[str]:
    return sorted(path.name for path in Path(root).iterdir() if path.is_dir())


def volume_stats(volume: np.ndarray) -> tuple[float, float]:
    foreground = volume[volume > 0]
    if foreground.size == 0:
        return 0.0, 1.0
    return float(foreground.mean()), float(foreground.std()) + 1e-8


def normalize_slice(image: np.ndarray, mean: float, std: float) -> np.ndarray:
    foreground = image > 0
    normalized = np.clip((image - mean) / std, -3.0, 3.0)
    normalized = (normalized + 3.0) / 6.0
    normalized[~foreground] = 0.0
    return normalized.astype(np.float32)


class BraTSSliceDataset(Dataset):
    """One item per nonempty axial slice, with four modalities and one mask."""

    def __init__(
        self,
        root: str | Path,
        patient_ids: list[str],
        preprocessed_root: str | Path | None = None,
        index_cache: str | Path | None = None,
        input_size: int = 224,
        brain_fraction: float = 0.05,
    ) -> None:
        self.root = Path(root)
        self.preprocessed_root = Path(preprocessed_root) if preprocessed_root else None
        self.patient_ids = list(patient_ids)
        self.input_size = input_size
        self.brain_fraction = brain_fraction
        self._statistics: dict[tuple[str, str], tuple[float, float]] = {}
        valid = self._indices(Path(index_cache) if index_cache else None)
        self.index = [(patient, axial) for patient in self.patient_ids for axial in valid[patient]]

    def _match(self, patient: str, suffix: str) -> Path:
        matches = sorted((self.root / patient).glob(f"*-{suffix}.nii.gz"))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected one '*-{suffix}.nii.gz' for patient '{patient}', found {len(matches)}."
            )
        return matches[0]

    def _modality_path(self, patient: str, modality: str) -> Path:
        if self.preprocessed_root:
            path = self.preprocessed_root / patient / f"{patient}-{modality}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"Missing preprocessed modality: {path}")
            return path
        return self._match(patient, modality)

    def segmentation_path(self, patient: str) -> Path:
        return self._match(patient, "seg")

    @staticmethod
    def _load_volume(path: Path):
        if path.suffix == ".npy":
            return np.load(path, mmap_mode="r")
        return nib.load(path).dataobj

    def volume_shape(self, patient: str) -> tuple[int, int, int]:
        return tuple(int(x) for x in nib.load(self.segmentation_path(patient)).shape)

    def _valid_slices(self, patient: str) -> list[int]:
        volume = self._load_volume(self._modality_path(patient, "t1n"))
        area = volume.shape[0] * volume.shape[1]
        return [
            axial
            for axial in range(volume.shape[2])
            if np.count_nonzero(np.asarray(volume[:, :, axial])) / area >= self.brain_fraction
        ]

    def _indices(self, cache_path: Path | None) -> dict[str, list[int]]:
        cache: dict[str, list[int]] = {}
        if cache_path and cache_path.is_file():
            with cache_path.open(encoding="utf-8") as handle:
                cache = json.load(handle)
        for patient in self.patient_ids:
            if patient not in cache:
                cache[patient] = self._valid_slices(patient)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w", encoding="utf-8") as handle:
                json.dump(cache, handle, indent=2)
        return cache

    def _slice(self, patient: str, modality: str, axial: int) -> np.ndarray:
        path = self._modality_path(patient, modality)
        image = np.array(self._load_volume(path)[:, :, axial], dtype=np.float32)
        if self.preprocessed_root:
            return image
        key = (patient, modality)
        if key not in self._statistics:
            volume = np.asarray(nib.load(path).dataobj, dtype=np.float32)
            self._statistics[key] = volume_stats(volume)
        return normalize_slice(image, *self._statistics[key])

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, object]:
        patient, axial = self.index[item]
        channels = [torch.from_numpy(self._slice(patient, modality, axial)) for modality in MODALITIES]
        image = torch.stack(channels).unsqueeze(0)
        image = F.interpolate(
            image, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False
        ).squeeze(0)
        label = np.array(nib.load(self.segmentation_path(patient)).dataobj[:, :, axial], dtype=np.int64)
        label[label == 4] = 3
        return {
            "image": image.float(),
            "label": torch.from_numpy(label),
            "patient": patient,
            "slice": axial,
        }

