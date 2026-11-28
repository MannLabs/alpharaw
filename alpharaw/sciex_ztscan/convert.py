"""ZT Scan .wiff / .wiff2 -> de-summed HDF, streamed to disk.

A ZT Scan MS2 spectrum as SCIEX writes it is a moving sum along Q1 (each ion appears in `box` consecutive spectra).
The converter removes that sum exactly and writes the ions per Q1 step, see ``client/desum_writer.py``. It streams one
Q1 position after the other and appends to the HDF, so the run is never held in memory.

Speed. The vendor API reads the ``.wiff.scan`` in a scattered order (the file is stored cycle by cycle, the converter
asks Q1 position by Q1 position), which is slow on network storage: H032_E384 A2 (38 GB scan file) took about 4 h read
directly from a parallel file system and 4.5 min when the raw files were first copied to a RAM disk. Hence
`stage_dir`: give a folder on fast local storage (``/dev/shm`` on Linux) and the raw files are copied there for the
conversion and removed afterwards. The copy needs as much room as the raw files (memory, for a RAM disk).
"""

import os
import shutil
import tempfile

from .server import ZTScanServer

RAW_EXTENSIONS = (".wiff", ".wiff.scan", ".wiff2", ".timeseries.data")


def raw_stem(wiff_path: str) -> str:
    """Path without the .wiff / .wiff2 extension."""
    for ext in (".wiff2", ".wiff"):
        if wiff_path.lower().endswith(ext):
            return wiff_path[: -len(ext)]
    raise ValueError(f"not a .wiff or .wiff2 file: {wiff_path}")


def convert_wiff_to_desummed_hdf(
    wiff_path: str,
    hdf_path: str = None,
    server_dir: str = None,
    stage_dir: str = None,
    num_producers: int = None,
    time_start: float = 0.0,
    time_end: float = 0.0,
) -> str:
    """Convert one ZT Scan acquisition to a de-summed HDF and return its path.

    Parameters
    ----------
    wiff_path : str
        The .wiff2 (or .wiff) of the acquisition; the .wiff.scan must lie beside it.
    hdf_path : str, optional
        Output file, by default ``<raw stem>.desummed.hdf`` beside the raw file.
    server_dir : str, optional
        Folder of the SCIEX server, by default from ``ALPHARAW_ZTSCAN_SERVER_DIR``. See :mod:`.server`.
    stage_dir : str, optional
        Folder on fast local storage to copy the raw files to for the conversion (e.g. ``/dev/shm``), by default
        ``ALPHARAW_ZTSCAN_STAGE_DIR`` if set, else no copy.
    num_producers : int, optional
        Parallel fetches from the server, by default half the CPUs (at least 4).
    time_start, time_end : float
        Retention-time range in minutes (0, 0 = the whole run).
    """
    wiff_path = os.path.abspath(wiff_path)
    stem = raw_stem(wiff_path)
    hdf_path = hdf_path or stem + ".desummed.hdf"
    stage_dir = stage_dir or os.environ.get("ALPHARAW_ZTSCAN_STAGE_DIR")
    os.environ["NUM_PRODUCERS"] = str(num_producers or max(4, (os.cpu_count() or 8) // 2))

    staged = None
    try:
        if stage_dir:
            staged = tempfile.mkdtemp(prefix="alpharaw_ztscan_raw_", dir=stage_dir)
            for ext in RAW_EXTENSIONS:
                if os.path.exists(stem + ext):
                    shutil.copy(stem + ext, staged)
            read_path = os.path.join(staged, os.path.basename(wiff_path))
        else:
            read_path = wiff_path
        with ZTScanServer(server_dir, work_dir=stage_dir) as srv:
            # imported here: importing the client generates the gRPC stubs on first use
            from .client.client import SciexClient
            from .client.desum_writer import convert_to_hdf_desummed

            tmp_out = hdf_path + ".writing"
            with SciexClient(host=srv.host, port=srv.port) as client:
                convert_to_hdf_desummed(client, read_path, tmp_out, time_start=time_start, time_end=time_end)
            os.replace(tmp_out, hdf_path)
    finally:
        if staged:
            shutil.rmtree(staged, ignore_errors=True)
    return hdf_path
