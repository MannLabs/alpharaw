import os
import queue
import threading
import time
from typing import List

import h5py
import hdf5plugin
import numpy as np
from tqdm import tqdm

from .client import ExperimentInfo, SciexClient


# Chunk sizes for HDF5 datasets — larger chunks = fewer resize calls
SPECTRUM_CHUNK_SIZE = 50_000
PEAK_CHUNK_SIZE = 5_000_000

# Number of parallel gRPC producer threads (configurable via env)
NUM_PRODUCERS = int(os.environ.get("NUM_PRODUCERS", "4"))

# Sentinel to signal end of data
_SENTINEL = None


def convert_to_hdf(
    client: SciexClient,
    wiff_path: str,
    output_path: str,
    convert_to_centroid: bool = False,
    time_start: float = 0.0,
    time_end: float = 0.0,
) -> None:
    """Convert SCIEX WIFF file to alpharaw-compatible HDF.

    Parallel pipelined approach:
    1. Multiple producer threads stream spectra via gRPC into a shared queue
    2. Consumer (main thread) accumulates large batches, writes to HDF

    Args:
        client: Connected SciexClient instance
        wiff_path: Path to WIFF file on server
        output_path: Path for output HDF file
        convert_to_centroid: Whether to convert spectra to centroid format
        time_start: Retention time (min) to start at. 0.0 = from the beginning.
        time_end: Retention time (min) to stop at. <= 0 means no limit, which
            is what `get_spectra` already treats as infinity, so the defaults
            reproduce the previous whole-file behaviour exactly.

    Note the range applies to the SPECTRA fetch only. The experiment list is
    unaffected (it is metadata), which is the same split the C# client has -
    there, `GetExperimentCyclesRequest` likewise takes no range.
    """
    t_start = time.time()

    sample_id = client.get_sample_id(wiff_path)
    print(f"Sample ID: {sample_id}")

    t_sample = time.time()

    experiments = client.get_experiments(sample_id)
    print(f"Found {len(experiments)} experiments")
    print(f"Using {NUM_PRODUCERS} producer threads")

    t_experiments = time.time()

    # Shared queue for all producers -> consumer
    data_queue: queue.Queue = queue.Queue(maxsize=NUM_PRODUCERS * 16)
    producer_errors: List[Exception] = []
    errors_lock = threading.Lock()

    # Distribute experiments across producers (round-robin)
    exp_batches: List[List[ExperimentInfo]] = [[] for _ in range(NUM_PRODUCERS)]
    for i, exp in enumerate(experiments):
        exp_batches[i % NUM_PRODUCERS].append(exp)

    producers_done = 0
    producers_done_lock = threading.Lock()

    def producer(exp_list: List[ExperimentInfo]):
        """Stream spectra from gRPC and enqueue batched buffers."""
        nonlocal producers_done
        try:
            buf_rt: List[float] = []
            buf_ms_level: List[int] = []
            buf_precursor_mz: List[float] = []
            buf_iso_lower: List[float] = []
            buf_iso_upper: List[float] = []
            buf_scan_lower: List[float] = []
            buf_scan_upper: List[float] = []
            buf_n_peaks: List[int] = []
            buf_mz: List[np.ndarray] = []
            buf_intensity: List[np.ndarray] = []
            buf_peak_count = 0

            for exp in exp_list:
                for spectrum in client.get_spectra(
                    sample_id, exp.id, convert_to_centroid=convert_to_centroid,
                    time_start=time_start, time_end=time_end
                ):
                    n_peaks = len(spectrum.mz)
                    if n_peaks == 0:
                        continue

                    iso_lower = 0.0
                    iso_upper = 0.0
                    precursor_mz = 0.0

                    # Priority: per-spectrum precursor > experiment isolation window > experiment selection window
                    if spectrum.precursor_isolation_target is not None:
                        precursor_mz = spectrum.precursor_isolation_target
                        iso_lower = spectrum.precursor_isolation_lower
                        iso_upper = spectrum.precursor_isolation_upper
                    elif exp.isolation_window_lower is not None:
                        iso_lower = exp.isolation_window_lower
                        iso_upper = exp.isolation_window_upper
                        precursor_mz = exp.isolation_window_target
                    elif exp.q1_mass_range_start > 0 and exp.q1_mass_range_end > 0:
                        iso_lower = exp.q1_mass_range_start
                        iso_upper = exp.q1_mass_range_end
                        precursor_mz = (iso_lower + iso_upper) / 2.0

                    buf_rt.append(spectrum.scan_start_time)
                    buf_ms_level.append(exp.ms_level)
                    buf_precursor_mz.append(precursor_mz)
                    buf_iso_lower.append(iso_lower)
                    buf_iso_upper.append(iso_upper)
                    buf_scan_lower.append(exp.q1_mass_range_start)
                    buf_scan_upper.append(exp.q1_mass_range_end)
                    buf_n_peaks.append(n_peaks)
                    buf_mz.append(spectrum.mz.astype(np.float32))
                    buf_intensity.append(spectrum.intensity.astype(np.float32))
                    buf_peak_count += n_peaks

                    if buf_peak_count >= PEAK_CHUNK_SIZE:
                        data_queue.put(("data", buf_rt, buf_ms_level, buf_precursor_mz,
                                        buf_iso_lower, buf_iso_upper,
                                        buf_scan_lower, buf_scan_upper,
                                        buf_n_peaks, buf_mz, buf_intensity))
                        buf_rt = []
                        buf_ms_level = []
                        buf_precursor_mz = []
                        buf_iso_lower = []
                        buf_iso_upper = []
                        buf_scan_lower = []
                        buf_scan_upper = []
                        buf_n_peaks = []
                        buf_mz = []
                        buf_intensity = []
                        buf_peak_count = 0

                data_queue.put(("exp_done",))

            # Flush remaining
            if buf_rt:
                data_queue.put(("data", buf_rt, buf_ms_level, buf_precursor_mz,
                                buf_iso_lower, buf_iso_upper,
                                buf_scan_lower, buf_scan_upper,
                                buf_n_peaks, buf_mz, buf_intensity))

        except Exception as e:
            with errors_lock:
                producer_errors.append(e)
        finally:
            with producers_done_lock:
                producers_done += 1
                if producers_done == NUM_PRODUCERS:
                    data_queue.put(_SENTINEL)

    # Start producer threads
    threads = []
    for i, exp_list in enumerate(exp_batches):
        if not exp_list:
            with producers_done_lock:
                producers_done += 1
            continue
        t = threading.Thread(target=producer, args=(exp_list,), daemon=True)
        t.start()
        threads.append(t)

    if not threads:
        print("No experiments to process.")
        return

    # Consumer: write to HDF from queue
    print(f"Streaming to {output_path}...")
    total_spectra = 0
    peak_offset = 0
    spec_idx_counter = 0
    consumer_write_time = 0.0

    with h5py.File(output_path, "w") as f:
        ms_data_grp = f.create_group("ms_data")

        # Create spectrum_df datasets (no compression — small data)
        spec_grp = ms_data_grp.create_group("spectrum_df")
        ds_spec_idx = spec_grp.create_dataset(
            "spec_idx", shape=(0,), dtype=np.int64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_peak_start = spec_grp.create_dataset(
            "peak_start_idx", shape=(0,), dtype=np.int64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_peak_stop = spec_grp.create_dataset(
            "peak_stop_idx", shape=(0,), dtype=np.int64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_rt = spec_grp.create_dataset(
            "rt", shape=(0,), dtype=np.float64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_ms_level = spec_grp.create_dataset(
            "ms_level", shape=(0,), dtype=np.int8,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_precursor_mz = spec_grp.create_dataset(
            "precursor_mz", shape=(0,), dtype=np.float64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_iso_lower = spec_grp.create_dataset(
            "isolation_lower_mz", shape=(0,), dtype=np.float64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_iso_upper = spec_grp.create_dataset(
            "isolation_upper_mz", shape=(0,), dtype=np.float64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_scan_lower = spec_grp.create_dataset(
            "scan_lower_mz", shape=(0,), dtype=np.float64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )
        ds_scan_upper = spec_grp.create_dataset(
            "scan_upper_mz", shape=(0,), dtype=np.float64,
            chunks=(SPECTRUM_CHUNK_SIZE,), maxshape=(None,),
        )

        # Create peak_df datasets (float32, blosc2+zstd for fast multithreaded compression)
        blosc_opts = hdf5plugin.Blosc2(cname="zstd", clevel=3, filters=hdf5plugin.Blosc2.SHUFFLE)
        peak_grp = ms_data_grp.create_group("peak_df")
        ds_mz = peak_grp.create_dataset(
            "mz", shape=(0,), dtype=np.float32,
            chunks=(PEAK_CHUNK_SIZE,), maxshape=(None,),
            **blosc_opts,
        )
        ds_intensity = peak_grp.create_dataset(
            "Intensity", shape=(0,), dtype=np.float32,
            chunks=(PEAK_CHUNK_SIZE,), maxshape=(None,),
            **blosc_opts,
        )

        pbar = tqdm(total=len(experiments), desc="Writing to HDF", unit=" exp")

        while True:
            item = data_queue.get()
            if item is _SENTINEL:
                break
            if item[0] == "exp_done":
                pbar.update(1)
                continue

            t_write_start = time.time()

            (_, batch_rt, batch_ms_level, batch_precursor_mz,
             batch_iso_lower, batch_iso_upper,
             batch_scan_lower, batch_scan_upper,
             batch_n_peaks, mz_list, intensity_list) = item

            n_batch = len(batch_rt)

            # Build peak start/stop indices
            peak_starts = np.empty(n_batch, dtype=np.int64)
            peak_stops = np.empty(n_batch, dtype=np.int64)
            pos = peak_offset
            for i, np_ in enumerate(batch_n_peaks):
                peak_starts[i] = pos
                pos += np_
                peak_stops[i] = pos
            peak_offset = pos

            spec_indices = np.arange(spec_idx_counter, spec_idx_counter + n_batch, dtype=np.int64)

            # Resize all spectrum datasets once
            old_spec_size = ds_rt.shape[0]
            new_spec_size = old_spec_size + n_batch
            ds_spec_idx.resize(new_spec_size, axis=0)
            ds_peak_start.resize(new_spec_size, axis=0)
            ds_peak_stop.resize(new_spec_size, axis=0)
            ds_rt.resize(new_spec_size, axis=0)
            ds_ms_level.resize(new_spec_size, axis=0)
            ds_precursor_mz.resize(new_spec_size, axis=0)
            ds_iso_lower.resize(new_spec_size, axis=0)
            ds_iso_upper.resize(new_spec_size, axis=0)
            ds_scan_lower.resize(new_spec_size, axis=0)
            ds_scan_upper.resize(new_spec_size, axis=0)

            # Write spectrum metadata
            s = slice(old_spec_size, new_spec_size)
            ds_spec_idx[s] = spec_indices
            ds_peak_start[s] = peak_starts
            ds_peak_stop[s] = peak_stops
            ds_rt[s] = np.array(batch_rt, dtype=np.float64)
            ds_ms_level[s] = np.array(batch_ms_level, dtype=np.int8)
            ds_precursor_mz[s] = np.array(batch_precursor_mz, dtype=np.float64)
            ds_iso_lower[s] = np.array(batch_iso_lower, dtype=np.float64)
            ds_iso_upper[s] = np.array(batch_iso_upper, dtype=np.float64)
            ds_scan_lower[s] = np.array(batch_scan_lower, dtype=np.float64)
            ds_scan_upper[s] = np.array(batch_scan_upper, dtype=np.float64)

            # Write peak data — single resize + write
            all_mz = np.concatenate(mz_list)
            all_intensity = np.concatenate(intensity_list)
            old_peak_size = ds_mz.shape[0]
            new_peak_size = old_peak_size + len(all_mz)
            ds_mz.resize(new_peak_size, axis=0)
            ds_intensity.resize(new_peak_size, axis=0)
            ds_mz[old_peak_size:new_peak_size] = all_mz
            ds_intensity[old_peak_size:new_peak_size] = all_intensity

            total_spectra += n_batch
            spec_idx_counter += n_batch
            consumer_write_time += time.time() - t_write_start

        pbar.close()

        # Write constant-value datasets at the end in one shot
        n_total = ds_rt.shape[0]
        spec_grp.create_dataset("precursor_charge", data=np.zeros(n_total, dtype=np.int8))
        spec_grp.create_dataset("nce", data=np.zeros(n_total, dtype=np.float32))
        spec_grp.create_dataset("injection_time", data=np.zeros(n_total, dtype=np.float32))
        spec_grp.create_dataset("activation", data=np.array([""] * n_total, dtype=object),
                                dtype=h5py.special_dtype(vlen=str))

    for t in threads:
        t.join()
    if producer_errors:
        raise producer_errors[0]

    t_end = time.time()
    elapsed = t_end - t_start

    # Timing report
    print(f"\n{'='*50}")
    print(f"TIMING REPORT")
    print(f"{'='*50}")
    print(f"  Get sample ID:       {t_sample - t_start:6.1f}s")
    print(f"  Get experiments:     {t_experiments - t_sample:6.1f}s")
    print(f"  HDF writing:         {consumer_write_time:6.1f}s  (consumer thread)")
    print(f"  Pipeline total:      {t_end - t_experiments:6.1f}s  (wall clock)")
    print(f"  Producer threads:    {NUM_PRODUCERS}")
    print(f"{'='*50}")
    print(f"  Spectra: {total_spectra:,}   Peaks: {peak_offset:,}")
    minutes, seconds = divmod(elapsed, 60)
    print(f"  Total time: {int(minutes)}m {seconds:.1f}s")
    print(f"{'='*50}")
