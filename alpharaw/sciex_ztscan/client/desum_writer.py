"""SCIEX ZT Scan -> alpharaw-style HDF with the vendor's Q1 moving sum removed.

ZT Scan MS2 spectra are a moving sum along Q1: the spectrum at Q1 position q
holds every ion of raw slices q-box+1 .. q (box measured per file; 6 on the
2.8 Th 0.56 Th-step method). Each ion therefore appears in `box` consecutive
spectra. The raw slices x are recovered exactly by

    x_q = y_q - y_{q-1} + x_{q-box}

along every sweep (cycle), starting at the bottom of the sweep where nothing
was transmitted before. Writing x instead of y gives independent Poisson
counts, ~4x fewer peaks and the true transmission function; y is recovered by
summing `box` neighbours, so nothing is lost.

Pipeline (same producer/consumer structure as hdf_writer):
  producers  stream whole experiments (= Q1 positions) over gRPC, with each
             spectrum's cycle id from GetExperimentCycles
  consumer   processes MS2 experiments in Q1 order (buffers the few that
             arrive early), de-sums each one with a single sorted merge on
             (cycle, exact float32 m/z) keys - all spectra share one TOF grid,
             so the m/z itself is an exact key - and appends to the HDF

Measured per file, before any de-summing, on the first PROBE MS2 experiments:
  ion quantum  per MS level; aborts if values are not whole multiples
  box length   mode of the run lengths of isolated single ions along Q1;
               aborts unless one length clearly dominates
Recorded as attributes of /ms_data: desummed, box_length, ion_cps_ms1,
ion_cps_ms2 (vendor quantum), step_time_s (measured), cps_per_ion_true
(= 1 / step_time_s, the true ion rate of one raw slice), sweeps_dropped.

Output peak_df: mz (float32) and ion_count (uint32; integer counts compress
to almost nothing in their unused high bytes). cps of a raw slice =
ion_count * cps_per_ion_true; the vendor's own convention = ion_count *
ion_cps_ms2.
"""
import os
import queue
import threading
import time
from typing import Dict, List, Optional

import h5py
import hdf5plugin
import numba
import numpy as np
from tqdm import tqdm

from .client import ExperimentInfo, SciexClient

NUM_PRODUCERS = int(os.environ.get("NUM_PRODUCERS", "4"))
PROBE = 16                      # MS2 experiments used to measure quantum and box
SPECTRUM_CHUNK = 50_000
PEAK_CHUNK = 5_000_000
_SENTINEL = None


# ----------------------------------------------------------------- measurement
def measure_quantum(values: np.ndarray) -> float:
    """Ion quantum (cps per ion) from intensity values that are whole multiples
    of it (rounded to integer cps by the vendor). Raises if they are not."""
    v = values[values > 0].astype(np.float64)
    if not len(v):
        raise ValueError("no positive intensities to measure the ion quantum")
    q0 = float(np.min(v))
    k = np.round(v / q0)
    sel = (k >= 10) & (k <= 2000)
    q = float(np.median(v[sel] / k[sel])) if sel.sum() > 100 else q0
    # REFINE BY LEAST SQUARES through the origin. The median of v/k is biased
    # when the quantum is a half-integer: the vendor rounds q*k half UP to whole
    # cps, so v/k is exact for even k and above q for odd k, and the median
    # sits on the edge between them (E376: 152.505 for a true 152.5, which
    # fails the check below at ~1,000 ions and would miscount by ~1 ion at
    # 30,000). The LS slope over all values is 152.5003.
    for _ in range(3):
        kk = np.round(v / q)
        q = float((v * kk).sum() / (kk * kk).sum())
    # THEN EXACT: a value rounded to whole cps confines the quantum to
    # [(v - 0.5)/k, (v + 0.5)/k), so it lies in the intersection over all
    # values; its midpoint carries no rounding bias at all (LS alone keeps
    # ~0.25 / mean(k) cps of the half-up rounding). Kept only when the
    # intervals do intersect, i.e. when every value really is a rounded k*q.
    kk = np.round(v / q)
    pos = kk > 0
    lo = float(((v[pos] - 0.5) / kk[pos]).max())
    hi = float(((v[pos] + 0.5) / kk[pos]).min())
    if lo <= hi:
        q = 0.5 * (lo + hi)
    frac = np.abs(v / q - np.round(v / q))
    if np.mean(frac < 0.02) < 0.999:
        raise ValueError(f"intensities are not whole multiples of a quantum "
                         f"(quantum {q:.3f}: only {np.mean(frac < 0.02):.4%} within 0.02 ion)")
    return q


def measure_box(probe: List[dict]) -> int:
    """Box length from isolated single-ion runs along Q1 across the probe
    experiments (consecutive Q1 positions, sparse high-m/z region)."""
    keys, pos, cnt = [], [], []
    for i, e in enumerate(probe):
        hi = e["mz"] > np.quantile(e["mz"], 0.9)
        keys.append(e["key"][hi]); pos.append(np.full(hi.sum(), i)); cnt.append(e["n"][hi])
    k, p, c = np.concatenate(keys), np.concatenate(pos), np.concatenate(cnt)
    o = np.lexsort((p, k))
    k, p, c = k[o], p[o], c[o]
    new = np.r_[True, (k[1:] != k[:-1]) | (p[1:] != p[:-1] + 1)]
    run = np.cumsum(new) - 1
    length = np.bincount(run)
    maxc = np.maximum.reduceat(c, np.flatnonzero(new))
    first = p[np.flatnonzero(new)]
    last = first + length - 1
    ok = (maxc == 1) & (first > 0) & (last < len(probe) - 1)
    if ok.sum() < 200:
        raise ValueError(f"too few isolated single-ion runs ({ok.sum()}) to measure the box")
    vals, counts = np.unique(length[ok], return_counts=True)
    box = int(vals[np.argmax(counts)])
    share = counts.max() / counts.sum()
    if share < 0.8:
        raise ValueError(f"no dominant single-ion run length (mode {box} holds only {share:.1%})")
    print(f"  box length {box} ({share:.1%} of {ok.sum():,} isolated single-ion runs)")
    return box


# ----------------------------------------------------------------- de-summing
@numba.njit(cache=True, nogil=True)
def _merge3(k1, v1, k2, v2, k3, v3):
    """FAST2 (2026-11-28): the same result as `_merge` for up to three (keys, values) vectors with ASCENDING keys, in one
    linear pass instead of concatenate + sort: per distinct key the sum of its values over all vectors, zeros dropped."""
    n1, n2, n3 = len(k1), len(k2), len(k3)
    ok = np.empty(n1 + n2 + n3, np.int64)
    ov = np.empty(n1 + n2 + n3, np.int64)
    i = j = l = m = 0
    big = np.iinfo(np.int64).max
    while i < n1 or j < n2 or l < n3:
        a = k1[i] if i < n1 else big
        b = k2[j] if j < n2 else big
        c = k3[l] if l < n3 else big
        key = a if a < b else b
        if c < key:
            key = c
        s = 0
        while i < n1 and k1[i] == key:
            s += v1[i]; i += 1
        while j < n2 and k2[j] == key:
            s += v2[j]; j += 1
        while l < n3 and k3[l] == key:
            s += v3[l]; l += 1
        if s != 0:
            ok[m] = key; ov[m] = s; m += 1
    return ok[:m].copy(), ov[:m].copy()


_EMPTY = np.zeros(0, np.int64)


def _ascending(k):
    return len(k) < 2 or bool(np.all(k[1:] >= k[:-1]))


def _merge(parts):
    """Sum several (keys, values) sparse vectors with sorted keys; drop zeros."""
    parts = [p for p in parts if p is not None and len(p[0])]
    if not parts:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    if len(parts) <= 3 and all(_ascending(p[0]) for p in parts):
        q = [(np.ascontiguousarray(p[0], np.int64), np.ascontiguousarray(p[1], np.int64)) for p in parts]
        q += [(_EMPTY, _EMPTY)] * (3 - len(q))
        return _merge3(q[0][0], q[0][1], q[1][0], q[1][1], q[2][0], q[2][1])
    k = np.concatenate([p[0] for p in parts])
    v = np.concatenate([p[1] for p in parts])
    o = np.argsort(k, kind="stable")
    k, v = k[o], v[o]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    s = np.add.reduceat(v, starts)
    uk = k[starts]
    nz = s != 0
    return uk[nz], s[nz]


def _key(cycle: np.ndarray, mz32: np.ndarray) -> np.ndarray:
    """(cycle, exact float32 m/z) -> one sortable int64 (positive float32 bit
    patterns sort like the values)."""
    return (cycle.astype(np.int64) << 32) | mz32.view(np.uint32).astype(np.int64)


# ----------------------------------------------------------------- HDF output
class _HDFOut:
    def __init__(self, path: str, counts: bool, group: str = "ms_data", f=None):
        self.f = h5py.File(path, "w") if f is None else f
        self.own_file = f is None
        g = self.f.require_group("ms_data")
        if group != "ms_data":
            g = g.create_group(group.split("/")[-1])
        self.g = g
        sg = g.create_group("spectrum_df")
        self.spec = {}
        for name, dt in [("spec_idx", np.int64), ("peak_start_idx", np.int64), ("peak_stop_idx", np.int64),
                         ("rt", np.float64), ("ms_level", np.int8), ("precursor_mz", np.float64),
                         ("isolation_lower_mz", np.float64), ("isolation_upper_mz", np.float64),
                         ("scan_lower_mz", np.float64), ("scan_upper_mz", np.float64), ("cycle", np.int32)]:
            self.spec[name] = sg.create_dataset(name, shape=(0,), dtype=dt, chunks=(SPECTRUM_CHUNK,),
                                                maxshape=(None,))
        blosc = hdf5plugin.Blosc2(cname="zstd", clevel=3, filters=hdf5plugin.Blosc2.SHUFFLE)
        pg = g.create_group("peak_df")
        self.mz = pg.create_dataset("mz", shape=(0,), dtype=np.float32, chunks=(PEAK_CHUNK,),
                                    maxshape=(None,), **blosc)
        self.counts = counts
        self.val = pg.create_dataset("ion_count" if counts else "Intensity", shape=(0,),
                                     dtype=np.uint32 if counts else np.float32, chunks=(PEAK_CHUNK,),
                                     maxshape=(None,), **blosc)
        self.n_spec = 0
        self.n_peak = 0
        self.t_write = 0.0

    def append(self, meta: Dict[str, np.ndarray], n_peaks: np.ndarray, mz: np.ndarray, val: np.ndarray):
        t0 = time.time()
        n = len(n_peaks)
        stops = self.n_peak + np.cumsum(n_peaks)
        starts = stops - n_peaks
        meta = dict(meta, spec_idx=np.arange(self.n_spec, self.n_spec + n), peak_start_idx=starts,
                    peak_stop_idx=stops)
        for name, ds in self.spec.items():
            ds.resize(self.n_spec + n, axis=0)
            ds[self.n_spec:self.n_spec + n] = meta[name]
        m = len(mz)
        self.mz.resize(self.n_peak + m, axis=0)
        self.val.resize(self.n_peak + m, axis=0)
        self.mz[self.n_peak:self.n_peak + m] = mz
        self.val[self.n_peak:self.n_peak + m] = val
        self.n_spec += n
        self.n_peak += m
        self.t_write += time.time() - t0

    def close(self, attrs: dict):
        n = self.n_spec
        sg = self.g["spectrum_df"]
        sg.create_dataset("precursor_charge", data=np.zeros(n, dtype=np.int8))
        sg.create_dataset("nce", data=np.zeros(n, dtype=np.float32))
        sg.create_dataset("injection_time", data=np.zeros(n, dtype=np.float32))
        sg.create_dataset("activation", data=np.array([""] * n, dtype=object),
                          dtype=h5py.special_dtype(vlen=str))
        for k, v in attrs.items():
            self.g.attrs[k] = v
        if self.own_file:
            self.f.close()


# ----------------------------------------------------------------- conversion
def convert_to_hdf_desummed(client: SciexClient, wiff_path: str, output_path: str,
                            validate_path: Optional[str] = None, convert_to_centroid: bool = False,
                            time_start: float = 0.0, time_end: float = 0.0) -> None:
    if convert_to_centroid:
        raise ValueError("de-summing works on profile data; centroid after deconvolution")
    t_start = time.time()
    sample_id = client.get_sample_id(wiff_path)
    experiments = client.get_experiments(sample_id)
    ms1 = [e for e in experiments if e.ms_level == 1]
    ms2 = sorted([e for e in experiments if e.ms_level == 2],
                 key=lambda e: e.isolation_window_target or (e.q1_mass_range_start + e.q1_mass_range_end) / 2)
    order = ms2 + ms1                             # MS2 in Q1 order, MS1 last
    print(f"{len(ms2)} MS2 experiments (Q1 positions), {len(ms1)} MS1; {NUM_PRODUCERS} producers")

    q: queue.Queue = queue.Queue(maxsize=NUM_PRODUCERS * 2)
    errors: List[Exception] = []
    batches = [list(range(i, len(order), NUM_PRODUCERS)) for i in range(NUM_PRODUCERS)]
    done = [0]
    lock = threading.Lock()

    def producer(idx_list):
        try:
            for i in idx_list:
                exp = order[i]
                rts, cyc = client.get_experiment_cycles(sample_id, exp.id)
                o_rt = np.argsort(rts)
                rts, cyc = rts[o_rt], cyc[o_rt]
                rt, n_pk, mz, inten, cycle = [], [], [], [], []
                for sp in client.get_spectra(sample_id, exp.id, time_start=time_start, time_end=time_end):
                    rt.append(sp.scan_start_time)
                    n_pk.append(len(sp.mz))
                    mz.append(sp.mz.astype(np.float32))
                    inten.append(sp.intensity)
                    j = int(np.clip(np.searchsorted(rts, sp.scan_start_time), 1, len(rts) - 1))
                    j = j - 1 if abs(rts[j - 1] - sp.scan_start_time) <= abs(rts[j] - sp.scan_start_time) else j
                    if abs(rts[j] - sp.scan_start_time) > 1e-6 / 60:
                        raise ValueError(f"spectrum at {sp.scan_start_time} min has no cycle in experiment {exp.id}")
                    cycle.append(int(cyc[j]))
                e = dict(rt=np.array(rt), n_peaks=np.array(n_pk, np.int64),
                         mz=np.concatenate(mz) if mz else np.zeros(0, np.float32),
                         intensity=np.concatenate(inten) if inten else np.zeros(0),
                         cycle=np.array(cycle, np.int64))
                # FAST (2026-11-28): the (cycle, m/z) key of every peak and whether the keys already ascend are worked
                # out here, in the producer thread (numpy releases the GIL), not in the single consumer thread
                e["key"] = _key(np.repeat(e["cycle"], e["n_peaks"]), e["mz"])
                e["key_sorted"] = bool(len(e["key"]) < 2 or np.all(e["key"][1:] >= e["key"][:-1]))
                q.put(("exp", i, e))
        except Exception as e:                       # noqa: BLE001
            with lock:
                errors.append(e)
        finally:
            with lock:
                done[0] += 1
                if done[0] == NUM_PRODUCERS:
                    q.put(_SENTINEL)

    threads = [threading.Thread(target=producer, args=(b,), daemon=True) for b in batches if b]
    with lock:
        done[0] += NUM_PRODUCERS - len(threads)
    for t in threads:
        t.start()

    out = _HDFOut(output_path, counts=True)
    # MS1 survey spectra are not moving-summed and their intensities are not
    # whole multiples of a quantum (measured on E335 A2: 50% within 0.02 of
    # one), so they are written unchanged, as float32 cps, in their own group
    out_ms1 = _HDFOut(None, counts=False, group="ms_data/ms1", f=out.f)
    ref = _HDFOut(validate_path, counts=False) if validate_path else None
    pending: Dict[int, dict] = {}
    nxt = 0
    probe: List[dict] = []
    box = None
    q_ms2 = q_ms1 = None
    hist: List[tuple] = []           # x of the last `box` MS2 positions
    y_prev = None
    valid_cycles = None
    valid_arr = None
    timer = dict(prepare=0.0, merge=0.0, post=0.0, wait=0.0)
    # FAST: the HDF is written by its own thread, in the order the consumer hands the positions over
    wq: queue.Queue = queue.Queue(maxsize=8)

    def writer():
        while True:
            w = wq.get()
            if w is None:
                return
            out.append(*w)
    wthread = threading.Thread(target=writer, daemon=True)
    wthread.start()
    step_dt = []
    rt_prev = None
    n_neg = 0
    pbar = tqdm(total=len(order), desc="de-summing", unit=" exp")

    def meta_for(exp: ExperimentInfo, e: dict, keep: np.ndarray):
        n = int(keep.sum())
        tgt = exp.isolation_window_target or 0.0
        return dict(rt=e["rt"][keep], ms_level=np.full(n, exp.ms_level, np.int8),
                    precursor_mz=np.full(n, tgt), isolation_lower_mz=np.full(n, exp.isolation_window_lower or 0.0),
                    isolation_upper_mz=np.full(n, exp.isolation_window_upper or 0.0),
                    scan_lower_mz=np.full(n, exp.q1_mass_range_start), scan_upper_mz=np.full(n, exp.q1_mass_range_end),
                    cycle=e["cycle"][keep].astype(np.int32))

    def process_ms2(i: int, e: dict):
        nonlocal y_prev, hist, valid_cycles, valid_arr, rt_prev, n_neg
        t0 = time.time()
        exp = order[i]
        if valid_cycles is None:
            # a sweep can only be inverted if it starts at the bottom of the run's
            # Q1 range: with a time range, the first sweep may be cut
            valid_cycles = set(e["cycle"].tolist())
            valid_arr = np.array(sorted(valid_cycles), np.int64)
        keep = np.isin(e["cycle"], valid_arr)
        if ref is not None:
            ref.append(meta_for(exp, e, keep), e["n_peaks"][keep],
                       *_rows(e, keep))
        # y of this position as (key, count), spectra of valid sweeps only
        if keep.all():
            key = e["key"]
            cnt = np.round(e["intensity"] / q_ms2).astype(np.int64)
            pre_sorted = e["key_sorted"]
        else:
            rows = np.repeat(np.arange(len(e["n_peaks"])), e["n_peaks"])
            sel = keep[rows]
            key = e["key"][sel]
            cnt = np.round(e["intensity"][sel] / q_ms2).astype(np.int64)
            pre_sorted = False
        if pre_sorted:
            # a stable sort of keys that already ascend leaves them as they are: same result, no sort
            yk, yv = key, cnt
        else:
            o = np.argsort(key, kind="stable")
            yk, yv = key[o], cnt[o]
        t1 = time.time(); timer["prepare"] += t1 - t0
        xk, xv = _merge([(yk, yv), (y_prev[0], -y_prev[1]) if y_prev is not None else None,
                         hist[0] if len(hist) == box else None])
        t2 = time.time(); timer["merge"] += t2 - t1
        neg = xv < 0
        n_neg += int(neg.sum())
        y_prev = (yk, yv)
        hist.append((xk, xv))
        if len(hist) > box:
            hist.pop(0)
        # step time: same cycle, previous Q1 position
        if rt_prev is not None:
            common = np.intersect1d(rt_prev[0], e["cycle"][keep], return_indices=True)
            if len(common[0]):
                step_dt.append(np.median(e["rt"][keep][common[2]] - rt_prev[1][common[1]]))
        rt_prev = (e["cycle"][keep], e["rt"][keep])
        # write: one spectrum per valid sweep, peaks = non-zero raw counts
        xc = (xk >> 32)
        cyc_keep = e["cycle"][keep]
        o2 = np.argsort(cyc_keep, kind="stable")
        sp_cyc = cyc_keep[o2]
        n_out = np.searchsorted(xc, sp_cyc, side="right") - np.searchsorted(xc, sp_cyc, side="left")
        meta = meta_for(exp, e, keep)
        meta = {k: v[o2] for k, v in meta.items()}
        mz_out = (xk & 0xFFFFFFFF).astype(np.uint32).view(np.float32)
        wq.put((meta, n_out, mz_out, np.clip(xv, 0, None).astype(np.uint32)))
        timer["post"] += time.time() - t2

    def _rows(e, keep):
        rows = np.repeat(np.arange(len(e["n_peaks"])), e["n_peaks"])
        s = keep[rows]
        return e["mz"][s], e["intensity"][s].astype(np.float32)

    while True:
        tw = time.time()
        item = q.get()
        timer["wait"] += time.time() - tw
        if item is _SENTINEL:
            break
        _, i, e = item
        pending[i] = e
        while nxt in pending:
            e = pending.pop(nxt)
            exp = order[nxt]
            if exp.ms_level == 1:
                keep = np.ones(len(e["n_peaks"]), bool)
                meta = meta_for(exp, e, keep)
                out_ms1.append(meta, e["n_peaks"], e["mz"], e["intensity"].astype(np.float32))
                if ref is not None:
                    ref.append(meta, e["n_peaks"], e["mz"], e["intensity"].astype(np.float32))
            elif box is None:
                probe.append(dict(e, idx=nxt))
                if len(probe) == min(PROBE, len(ms2)):
                    q_ms2 = measure_quantum(np.concatenate([p["intensity"] for p in probe]))
                    pk = []
                    for p in probe:
                        rows = np.repeat(np.arange(len(p["n_peaks"])), p["n_peaks"])
                        pk.append(dict(key=_key(p["cycle"][rows], p["mz"]), mz=p["mz"],
                                       n=np.round(p["intensity"] / q_ms2).astype(np.int64)))
                    box = measure_box(pk)
                    print(f"  ion quantum MS2 {q_ms2:.3f} cps")
                    for p in probe:
                        process_ms2(p["idx"], p)
                    probe = []
            else:
                process_ms2(nxt, e)
            nxt += 1
            pbar.update(1)
    pbar.close()
    for t in threads:
        t.join()
    wq.put(None)
    wthread.join()
    print("consumer seconds: " + ", ".join(f"{k} {v:.0f}" for k, v in timer.items()))
    if errors:
        raise errors[0]
    step = float(np.median(step_dt)) * 60.0 if step_dt else float("nan")
    out_ms1.close(dict(note="MS1 survey spectra, unchanged vendor intensities (cps)"))
    attrs = dict(desummed=1, box_length=int(box), ion_cps_ms2=float(q_ms2),
                 step_time_s=step, cps_per_ion_true=1.0 / step if step > 0 else float("nan"),
                 sweeps_dropped=0, negative_raw_cells=n_neg,
                 note="spectrum_df/peak_df: MS2 only; peak_df/ion_count = raw ions per Q1 step "
                      "(vendor moving sum inverted); true cps = ion_count * cps_per_ion_true; vendor "
                      "convention = ion_count * ion_cps_ms2. MS1 survey spectra in ms_data/ms1 (cps).")
    out.close(attrs)
    if ref is not None:
        ref.close(dict(desummed=0, note="vendor spectra of the same fetch, for validation"))
    el = time.time() - t_start
    print(f"\nwrote {out.n_spec:,} spectra, {out.n_peak:,} raw peaks; box {box}, step {step * 1e3:.4f} ms, "
          f"true cps per ion {attrs['cps_per_ion_true']:.1f}, vendor {q_ms2:.2f}; negative raw cells {n_neg}")
    print(f"HDF writing {out.t_write:.1f} s (+ validation copy {ref.t_write if ref else 0:.1f} s); "
          f"total {el:.1f} s")
