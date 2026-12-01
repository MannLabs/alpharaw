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
