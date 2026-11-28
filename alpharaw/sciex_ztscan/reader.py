"""SCIEX ZT Scan (scanning quadrupole) data as :class:`alpharaw.ms_data_base.MSData_Base`.

What is loaded is the DE-SUMMED run: per Q1 step and cycle the ions of that step alone, not SCIEX' moving sum along
Q1 (see :mod:`alpharaw.sciex_ztscan.convert`). `peak_df.intensity` is therefore an ION COUNT, and one spectrum is one
Q1 step of one cycle:

    spectrum_df   one row per (cycle, Q1 step), in acquisition order: `cycle`, `rt` (min), `precursor_mz` (the Q1
                  position of the step), `isolation_lower_mz` / `isolation_upper_mz` AS THE FILE LABELS THEM (the
                  step, about 0.6 Th - a step TRANSMITS about 2.8 Th; calibrating that is left to the consumer,
                  because it has to be measured on each run), `ms_level` 2
    peak_df       `mz` (float32), `intensity` (float32, ions)
    ztscan        the file's attributes: `box_length`, `ion_cps_ms2`, `step_time_s`, `cps_per_ion_true`, ...
                  (cps of a step = ions x `cps_per_ion_true`; SCIEX' own convention = ions x `ion_cps_ms2`)

The MS1 survey scans are stored unchanged by the converter (vendor intensities in cps, group ms_data/ms1) and are only
loaded with ``load_ms1=True``; they then follow alpharaw's MS1 convention (no isolation window, precursor -1).

Input is either a de-summed HDF written by the converter, or a .wiff / .wiff2, which is converted first (to
``<raw stem>.desummed.hdf`` beside it, reused when it is already there). Converting needs the SCIEX server and its
licence, see :mod:`alpharaw.sciex_ztscan.server` and ``docs/sciex_ztscan.md``.

Registered as "sciex_ztscan" and "ztscan" by :func:`register_readers`.
"""

import os

import h5py
import numpy as np
import pandas as pd

from ..ms_data_base import MSData_Base, ms_reader_provider
from .convert import convert_wiff_to_desummed_hdf, raw_stem

try:  # the converter writes blosc2-compressed datasets
    import hdf5plugin  # noqa: F401
except ImportError:  # pragma: no cover
    hdf5plugin = None

_SPECTRUM_COLUMNS = (
    "cycle",
    "isolation_lower_mz",
    "isolation_upper_mz",
    "peak_start_idx",
    "peak_stop_idx",
    "precursor_mz",
    "rt",
)


class ZTScanData(MSData_Base):
    """Load a de-summed ZT Scan run. See the module docstring for the layout."""

    def __init__(self, centroided: bool = False, save_as_hdf: bool = False, load_ms1: bool = False, **kwargs):
        """
        Parameters
        ----------
        centroided : bool, optional
            Ignored: the run is profile data in ions and is never centroided here.
        save_as_hdf : bool, optional
            Ignored: the de-summed HDF is the stored form.
        load_ms1 : bool, optional
            Also load the MS1 survey scans, by default False.
        """
        super().__init__(centroided=False, save_as_hdf=False, **kwargs)
        self.file_type = "sciex_ztscan"
        self.load_ms1 = load_ms1
        self.ztscan = {}
        self.server_dir = kwargs.get("server_dir")
        self.stage_dir = kwargs.get("stage_dir")

    def import_raw(self, raw_file_path: str):
        """Load a de-summed HDF, or convert a .wiff / .wiff2 and load the result."""
        self.raw_file_path = raw_file_path
        if raw_file_path.lower().endswith((".wiff", ".wiff2")):
            hdf_path = raw_stem(os.path.abspath(raw_file_path)) + ".desummed.hdf"
            if not os.path.exists(hdf_path):
                convert_wiff_to_desummed_hdf(
                    raw_file_path, hdf_path, server_dir=self.server_dir, stage_dir=self.stage_dir
                )
        else:
            hdf_path = raw_file_path
        self._load_desummed(hdf_path)
        self._check_df()

    def _load_desummed(self, hdf_path: str):
        with h5py.File(hdf_path, "r") as f:
            g = f["ms_data"]
            if int(g.attrs.get("desummed", 0)) != 1:
                raise ValueError(
                    f"{hdf_path} is not a de-summed ZT Scan file (attribute ms_data@desummed is missing or 0)"
                )
            self.ztscan = {k: (v.item() if hasattr(v, "item") else v) for k, v in g.attrs.items()}
            spec = pd.DataFrame({k: g["spectrum_df"][k][:] for k in _SPECTRUM_COLUMNS})
            # stored grouped by Q1 position (all cycles of one position together), the order the converter streams
            # them in; a position's peaks are one contiguous slice. Loaded position by position, then the SPECTRUM
            # table is put into acquisition order - the peak arrays are not reordered, the spectra point into them.
            spec["_q"] = pd.factorize(spec["isolation_lower_mz"], sort=True)[0]
            spec = spec.sort_values(["_q", "cycle"]).reset_index(drop=True)
            first = spec.groupby("_q")["peak_start_idx"].min().to_numpy()
            last = spec.groupby("_q")["peak_stop_idx"].max().to_numpy()
            base = np.r_[0, np.cumsum(last - first)]
            mz = np.empty(base[-1], np.float32)
            intensity = np.empty(base[-1], np.float32)
            for q in range(len(first)):
                mz[base[q] : base[q + 1]] = g["peak_df/mz"][first[q] : last[q]]
                intensity[base[q] : base[q + 1]] = g["peak_df/ion_count"][first[q] : last[q]]
            shift = (base[:-1] - first)[spec["_q"].to_numpy()]
            spec["peak_start_idx"] += shift
            spec["peak_stop_idx"] += shift
            spec["ms_level"] = np.int8(2)
            if self.load_ms1 and "ms1" in g:
                h = g["ms1"]
                ms1 = pd.DataFrame({k: h["spectrum_df"][k][:] for k in _SPECTRUM_COLUMNS})
                ms1["_q"] = -1
                ms1["ms_level"] = np.int8(1)
                ms1[["isolation_lower_mz", "isolation_upper_mz", "precursor_mz"]] = -1.0
                a, e = int(ms1["peak_start_idx"].min()), int(ms1["peak_stop_idx"].max())
                ms1["peak_start_idx"] += len(mz) - a
                ms1["peak_stop_idx"] += len(mz) - a
                mz = np.concatenate([mz, h["peak_df/mz"][a:e].astype(np.float32)])
                intensity = np.concatenate([intensity, h["peak_df/Intensity"][a:e].astype(np.float32)])
                spec = pd.concat([spec, ms1], ignore_index=True)
        spec = spec.sort_values(["cycle", "_q"]).drop(columns="_q").reset_index(drop=True)
        spec["spec_idx"] = np.arange(len(spec), dtype=np.int64)
        spec["precursor_charge"] = np.int8(0)
        spec["nce"] = np.float32(0)
        spec["injection_time"] = np.float32(0)
        spec["activation"] = "CID"
        self.spectrum_df = spec
        self.peak_df = pd.DataFrame({"mz": mz, "intensity": intensity})


def register_readers():
    """Register :class:`ZTScanData` as "sciex_ztscan" and "ztscan" in :obj:`alpharaw.ms_data_base.ms_reader_provider`."""
    ms_reader_provider.register_reader("sciex_ztscan", ZTScanData)
    ms_reader_provider.register_reader("ztscan", ZTScanData)
