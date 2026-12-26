"""Conventional (stepped-window) SCIEX DIA read through the same data access API as ZT Scan.

The API client writes such a run with :func:`alpharaw.sciex_ztscan.convert.convert_wiff_to_vendor_hdf`: every profile
spectrum as SCIEX stores it, all samples, intensity in counts per second. Unlike :class:`alpharaw.sciex.SciexWiffData`
nothing is removed (that reader keeps the 2,000 strongest peaks of a spectrum by default, and most MS2 spectra of a
DIA run are at that limit).

What this reader repairs in the spectrum table of such an export, measured on H032_E384 A6 (200 windows, 4 Th):

- The spectra are stored experiment by experiment (all cycles of one window together). They are put into acquisition
  order (retention time); the peak arrays are not reordered, the spectra point into them.
- For a conventional DIA spectrum the API gives the BOUNDS of the isolation window in the fields `LowerOffset` and
  `UpperOffset` (362.0 and 366.0 for the target 362.74), not offsets from the target. A client that treats them as
  offsets writes `target - lower` and `target + upper` (0.74 and 728.74). Windows stored that way are recognised and
  turned back, see `repair_isolation_windows`.
- MS1 survey spectra come with the largest float as upper bound and target; they get alpharaw's MS1 convention (-1).

    spectrum_df   `spec_idx`, `rt` (min), `ms_level`, `precursor_mz` (window centre), `isolation_lower_mz`,
                  `isolation_upper_mz`, `peak_start_idx`, `peak_stop_idx`, ... in acquisition order
    peak_df       `mz` (float32), `intensity` (float32, counts per second; ions = intensity x accumulation time)

Registered as "sciex_api" by :func:`register_readers`.
"""

import os

import h5py
import numpy as np
import pandas as pd

from ..ms_data_base import MSData_Base, ms_reader_provider
from .convert import convert_wiff_to_vendor_hdf, raw_stem

try:  # the converter writes blosc2-compressed datasets
    import hdf5plugin  # noqa: F401
except ImportError:  # pragma: no cover
    hdf5plugin = None

GROUP = "ms_data"
# Datasets that tell an export of the API client's plain writer from other alpharaw HDF files.
VENDOR_INTENSITY_DATASET = f"{GROUP}/peak_df/Intensity"
VENDOR_SCAN_RANGE_DATASET = f"{GROUP}/spectrum_df/scan_lower_mz"
DESUMMED_ION_COUNT_DATASET = f"{GROUP}/peak_df/ion_count"

_SPECTRUM_COLUMNS = (
    "rt",
    "ms_level",
    "precursor_mz",
    "isolation_lower_mz",
    "isolation_upper_mz",
    "peak_start_idx",
    "peak_stop_idx",
)


def is_vendor_api_hdf(hdf_path: str) -> bool:
    """Return whether `hdf_path` is a run written by the API client's plain writer (vendor spectra, not de-summed)."""
    with h5py.File(hdf_path, "r") as f:
        return (
            VENDOR_INTENSITY_DATASET in f
            and VENDOR_SCAN_RANGE_DATASET in f
            and DESUMMED_ION_COUNT_DATASET not in f
        )


def repair_isolation_windows(
    target: np.ndarray, lower: np.ndarray, upper: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return centre, lower and upper bound of isolation windows that may be stored as `target -+ bound`.

    A window whose bounds were taken for offsets is stored as `lower = target - true lower bound` and
    `upper = target + true upper bound`, e.g. 0.74 and 728.74 for the target 362.74 and the window 362 to 366. Such
    a row has `upper - target > target`, which a real window never has (its upper bound would be more than twice
    its target). Rows that already hold bounds are kept.
    The centre returned is the middle of the window, not the API's target (which is not the centre: 362.74 for the
    window 362 to 366).
    """
    target = np.asarray(target, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64).copy()
    upper = np.asarray(upper, dtype=np.float64).copy()
    stored_as_offsets = (target > 0) & (upper - target > target) & (lower < target)
    true_lower = target - lower
    true_upper = upper - target
    lower[stored_as_offsets] = true_lower[stored_as_offsets]
    upper[stored_as_offsets] = true_upper[stored_as_offsets]
    return (lower + upper) / 2, lower, upper


def read_vendor_api_hdf(hdf_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a run written by the API client's plain writer as `(spectrum_df, peak_df)`, see the module docstring."""
    with h5py.File(hdf_path, "r") as f:
        g = f[GROUP]
        spec = pd.DataFrame({k: g["spectrum_df"][k][:] for k in _SPECTRUM_COLUMNS})
        mz = g["peak_df/mz"][:].astype(np.float32, copy=False)
        intensity = g["peak_df/Intensity"][:].astype(np.float32, copy=False)
    is_ms1 = spec["ms_level"].to_numpy() == 1
    centre, lower, upper = repair_isolation_windows(
        np.where(is_ms1, 0.0, spec["precursor_mz"].to_numpy()),
        np.where(is_ms1, 0.0, spec["isolation_lower_mz"].to_numpy()),
        np.where(is_ms1, 0.0, spec["isolation_upper_mz"].to_numpy()),
    )
    spec["precursor_mz"] = np.where(is_ms1, -1.0, centre)
    spec["isolation_lower_mz"] = np.where(is_ms1, -1.0, lower)
    spec["isolation_upper_mz"] = np.where(is_ms1, -1.0, upper)
    spec = spec.sort_values("rt", kind="stable").reset_index(drop=True)
    spec["spec_idx"] = np.arange(len(spec), dtype=np.int64)
    spec["ms_level"] = spec["ms_level"].astype(np.int8)
    spec["precursor_charge"] = np.int8(0)
    spec["nce"] = np.float32(0)
    spec["injection_time"] = np.float32(0)
    spec["activation"] = "CID"
    return spec, pd.DataFrame({"mz": mz, "intensity": intensity})


class SciexApiData(MSData_Base):
    """Conventional SCIEX DIA (or any non-ZT-Scan acquisition) read through the data access API, all profile samples."""

    def __init__(self, centroided: bool = False, save_as_hdf: bool = False, **kwargs):
        """
        Parameters
        ----------
        centroided : bool, optional
            Ignored: the spectra are profile data and are never centroided here.
        save_as_hdf : bool, optional
            Ignored: the export of the API client is the stored form.
        """
        super().__init__(centroided=False, save_as_hdf=False, **kwargs)
        self.file_type = "sciex_api"
        self.server_dir = kwargs.get("server_dir")
        self.stage_dir = kwargs.get("stage_dir")

    def import_raw(self, raw_file_path: str):
        """Load an export of the API client, or convert a .wiff / .wiff2 and load the result."""
        self.raw_file_path = raw_file_path
        if raw_file_path.lower().endswith((".wiff", ".wiff2")):
            hdf_path = raw_stem(os.path.abspath(raw_file_path)) + ".vendor.hdf"
            if not os.path.exists(hdf_path):
                convert_wiff_to_vendor_hdf(
                    raw_file_path, hdf_path, server_dir=self.server_dir, stage_dir=self.stage_dir
                )
        else:
            hdf_path = raw_file_path
        self.spectrum_df, self.peak_df = read_vendor_api_hdf(hdf_path)
        self._check_df()


def register_readers():
    """Register :class:`SciexApiData` as "sciex_api" in :obj:`alpharaw.ms_data_base.ms_reader_provider`."""
    ms_reader_provider.register_reader("sciex_api", SciexApiData)
