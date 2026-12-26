"""Tests of the ZT Scan support that need neither the SCIEX server nor a raw file."""

import json
import os

import h5py
import numpy as np
import pytest

from alpharaw.sciex_ztscan import server as zt_server
from alpharaw.sciex_ztscan.reader import ZTScanData


def _write_desummed(path, n_cycles=3, n_q1=4):
    """A tiny de-summed file in the converter's layout: grouped by Q1 position, cycles ascending within one."""
    rng = np.random.default_rng(0)
    rows, mz, ions = [], [], []
    start = 0
    for q in range(n_q1):
        for c in range(n_cycles):
            n = int(rng.integers(1, 5))
            mz.append(np.sort(rng.uniform(100, 1000, n)).astype(np.float32))
            ions.append(rng.integers(1, 50, n).astype(np.uint32))
            rows.append((c, 400.0 + 0.6 * q - 0.3, 400.0 + 0.6 * q + 0.3, start, start + n, 400.0 + 0.6 * q, c * 0.03 + q * 1e-4))
            start += n
    with h5py.File(path, "w") as f:
        g = f.create_group("ms_data")
        g.attrs["desummed"] = 1
        g.attrs["box_length"] = 6
        s = g.create_group("spectrum_df")
        for i, name in enumerate(["cycle", "isolation_lower_mz", "isolation_upper_mz", "peak_start_idx", "peak_stop_idx", "precursor_mz", "rt"]):
            s.create_dataset(name, data=np.array([r[i] for r in rows]))
        p = g.create_group("peak_df")
        p.create_dataset("mz", data=np.concatenate(mz))
        p.create_dataset("ion_count", data=np.concatenate(ions))
    return rows, np.concatenate(mz), np.concatenate(ions)


def test_reader_puts_spectra_in_acquisition_order_and_keeps_every_peak(tmp_path):
    path = str(tmp_path / "run.desummed.hdf")
    rows, mz, ions = _write_desummed(path)
    ms = ZTScanData()
    ms.import_raw(path)
    s = ms.spectrum_df
    assert len(s) == len(rows)
    # acquisition order: cycle by cycle, Q1 ascending within a cycle
    assert (np.diff(s["cycle"].to_numpy()) >= 0).all()
    assert (s.groupby("cycle")["precursor_mz"].apply(lambda v: (np.diff(v) > 0).all())).all()
    assert (s["spec_idx"].to_numpy() == np.arange(len(s))).all()
    assert ms.ztscan["box_length"] == 6
    # every spectrum still points at its own peaks, as ions
    by_key = {(r[0], round(r[5], 4)): (mz[r[3] : r[4]], ions[r[3] : r[4]]) for r in rows}
    for _, r in s.iterrows():
        m, i = by_key[(int(r["cycle"]), round(float(r["precursor_mz"]), 4))]
        got = ms.peak_df.iloc[int(r["peak_start_idx"]) : int(r["peak_stop_idx"])]
        np.testing.assert_array_equal(got["mz"].to_numpy(), m)
        np.testing.assert_array_equal(got["intensity"].to_numpy(), i.astype(np.float32))


def test_reader_refuses_a_file_that_is_not_desummed(tmp_path):
    path = str(tmp_path / "vendor.hdf")
    _write_desummed(path)
    with h5py.File(path, "a") as f:
        f["ms_data"].attrs["desummed"] = 0
    with pytest.raises(ValueError, match="not a de-summed"):
        ZTScanData().import_raw(path)


def _server_folder(tmp_path, key):
    d = tmp_path / "Server-linux-x64"
    d.mkdir()
    (d / zt_server.SERVER_BINARY).write_text("")
    (d / zt_server.SETTINGS_FILE).write_text(json.dumps({"Port": "50051", "Host": "0.0.0.0", "License": "lab.license"}))
    if key is not None:
        (d / "lab.license").write_text(f"<license><key_data>{key}</key_data></license>")
    return str(d)


def test_license_check_names_the_file_when_the_key_is_missing(tmp_path):
    d = _server_folder(tmp_path, key="   ")
    with pytest.raises(zt_server.ZTScanServerError, match="lab.license"):
        zt_server.check_license(d)


def test_license_check_names_the_file_when_there_is_no_file(tmp_path):
    d = _server_folder(tmp_path, key=None)
    with pytest.raises(zt_server.ZTScanServerError, match="lab.license"):
        zt_server.check_license(d)


def test_license_check_passes_with_a_key(tmp_path):
    d = _server_folder(tmp_path, key="abc")
    assert zt_server.check_license(d) == os.path.join(d, "lab.license")


def test_server_dir_must_be_given(monkeypatch):
    monkeypatch.delenv(zt_server.SERVER_DIR_ENV, raising=False)
    with pytest.raises(zt_server.ZTScanServerError, match=zt_server.SERVER_DIR_ENV):
        zt_server.server_dir()


def _write_vendor(path, n_cycles=3):
    """A tiny conventional DIA run in the layout of the API client's plain writer: stored experiment by experiment,
    isolation windows as `target -+ bound`, MS1 with the largest float as upper bound and target."""
    rng = np.random.default_rng(1)
    # experiment 0 = MS1, then two windows: 360 to 363 (target 360.5558) and 362 to 366 (target 362.7396)
    experiments = [(1, np.finfo(np.float64).max / 2, 0.0, np.finfo(np.float64).max), (2, 360.5558, 360.0, 363.0), (2, 362.7396, 362.0, 366.0)]
    rows, mz, intensity = [], [], []
    start = 0
    for e, (level, target, low, high) in enumerate(experiments):
        for c in range(n_cycles):
            n = int(rng.integers(1, 5))
            mz.append(np.sort(rng.uniform(100, 1000, n)).astype(np.float32))
            intensity.append(rng.uniform(10, 500, n).astype(np.float32))
            stored_low, stored_high = (low, high) if level == 1 else (target - low, target + high)
            rows.append((c * 0.03 + e * 1e-4, level, target, stored_low, stored_high, start, start + n))
            start += n
    with h5py.File(path, "w") as f:
        g = f.create_group("ms_data")
        s = g.create_group("spectrum_df")
        names = ["rt", "ms_level", "precursor_mz", "isolation_lower_mz", "isolation_upper_mz", "peak_start_idx", "peak_stop_idx"]
        for i, name in enumerate(names):
            s.create_dataset(name, data=np.array([r[i] for r in rows]))
        s.create_dataset("scan_lower_mz", data=np.full(len(rows), 100.0))
        p = g.create_group("peak_df")
        p.create_dataset("mz", data=np.concatenate(mz))
        p.create_dataset("Intensity", data=np.concatenate(intensity))
    return rows, np.concatenate(mz), np.concatenate(intensity)


def test_api_dia_reader_restores_windows_order_and_every_peak(tmp_path):
    from alpharaw.sciex_ztscan.dia import SciexApiData, is_vendor_api_hdf

    path = str(tmp_path / "run.vendor.hdf")
    rows, mz, intensity = _write_vendor(path)
    assert is_vendor_api_hdf(path)

    ms = SciexApiData()
    ms.import_raw(path)
    spec = ms.spectrum_df

    # acquisition order: MS1, window 1, window 2 in every cycle
    assert spec["rt"].is_monotonic_increasing
    assert spec["ms_level"].tolist() == [1, 2, 2] * 3
    # MS1 follows alpharaw's convention, the windows are the true bounds with their centre
    ms1 = spec[spec["ms_level"] == 1]
    assert (ms1[["precursor_mz", "isolation_lower_mz", "isolation_upper_mz"]] == -1).all().all()
    first_cycle = spec.iloc[1:3]
    np.testing.assert_allclose(first_cycle["isolation_lower_mz"], [360.0, 362.0], atol=1e-9)
    np.testing.assert_allclose(first_cycle["isolation_upper_mz"], [363.0, 366.0], atol=1e-9)
    np.testing.assert_allclose(first_cycle["precursor_mz"], [361.5, 364.0], atol=1e-9)
    # every spectrum still points at its own peaks
    by_rt = sorted(rows, key=lambda r: r[0])
    for (_, _, _, _, _, a, b), (_, row) in zip(by_rt, spec.iterrows()):
        got = ms.peak_df.iloc[row["peak_start_idx"] : row["peak_stop_idx"]]
        np.testing.assert_array_equal(got["mz"].to_numpy(), mz[a:b])
        np.testing.assert_array_equal(got["intensity"].to_numpy(), intensity[a:b])
    assert len(ms.peak_df) == len(mz)


def test_api_dia_reader_keeps_windows_that_are_already_bounds():
    from alpharaw.sciex_ztscan.dia import repair_isolation_windows

    centre, lower, upper = repair_isolation_windows([364.0, 362.7396], [362.0, 0.7396], [366.0, 728.7396])

    np.testing.assert_allclose(lower, [362.0, 362.0], atol=1e-9)
    np.testing.assert_allclose(upper, [366.0, 366.0], atol=1e-9)
    np.testing.assert_allclose(centre, [364.0, 364.0], atol=1e-9)


def test_desummed_file_is_not_taken_for_an_api_dia_export(tmp_path):
    from alpharaw.sciex_ztscan.dia import is_vendor_api_hdf

    path = str(tmp_path / "run.desummed.hdf")
    _write_desummed(path)

    assert not is_vendor_api_hdf(path)


def test_linear_merge_equals_concatenate_and_sort():
    pytest.importorskip("grpc")
    pytest.importorskip("grpc_tools")
    pytest.importorskip("hdf5plugin")
    from alpharaw.sciex_ztscan.client import desum_writer as dw

    def reference(parts):
        parts = [p for p in parts if p is not None and len(p[0])]
        if not parts:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        k = np.concatenate([p[0] for p in parts])
        v = np.concatenate([p[1] for p in parts])
        o = np.argsort(k, kind="stable")
        k, v = k[o], v[o]
        starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
        s = np.add.reduceat(v, starts)
        nz = s != 0
        return k[starts][nz], s[nz]

    rng = np.random.default_rng(0)
    for _ in range(200):
        parts = []
        for _ in range(int(rng.integers(1, 4))):
            n = int(rng.integers(0, 200))
            part = (np.sort(rng.integers(0, 150, n)).astype(np.int64), rng.integers(-3, 4, n).astype(np.int64))
            parts.append(part if rng.random() > 0.1 else None)
        a, b = reference(parts), dw._merge(parts)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])
