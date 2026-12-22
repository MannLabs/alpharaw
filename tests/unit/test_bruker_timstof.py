import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd
import pytest
import pyzstd

from alpharaw.bruker.timstof import TimsTOFBase

SCAN_COUNT = 4
MS1 = 0
MS2_DDA_PASEF = 8


def _encode_frame(peaks):
    """Encode (scan, tof_index, intensity) peaks, sorted by scan and tof_index, as a frame of analysis.tdf_bin."""
    peaks = np.array(peaks, dtype=np.uint32)
    scans, tof_indices, intensities = peaks.T
    is_first_of_scan = np.diff(scans, prepend=SCAN_COUNT) != 0
    tof_steps = np.where(
        is_first_of_scan, tof_indices + 1, np.diff(tof_indices, prepend=0)
    )
    peak_counts = np.bincount(scans, minlength=SCAN_COUNT)
    values = np.column_stack([tof_steps, intensities]).ravel()
    words = np.concatenate([[SCAN_COUNT], 2 * peak_counts[:-1], values])
    data = pyzstd.compress(
        words.astype(np.uint32).view(np.uint8).reshape(-1, 4).T.tobytes()
    )
    return np.array([8 + len(data), SCAN_COUNT], dtype=np.uint32).tobytes() + data


@pytest.fixture
def write_d_folder(tmp_path):
    """Write a small ddaPASEF .d folder with the given types of frames."""

    def write(frame_types):
        frame_peaks = [
            [(0, 10 + i, 100 + i), (2, 20, 200), (2, 30 + i, 300), (3, 5, 65535)]
            for i in range(len(frame_types))
        ]
        blocks = [_encode_frame(peaks) for peaks in frame_peaks]
        folder = tmp_path / "test.d"
        folder.mkdir()
        (folder / "analysis.tdf_bin").write_bytes(b"".join(blocks))
        frame_ids = np.arange(len(frame_types)) + 1
        tables = {
            "GlobalMetadata": pd.DataFrame(
                {
                    "TimsCompressionType": "2",
                    "MaxNumPeaksPerScan": "100",
                    "DigitizerNumSamples": "1000",
                    "OneOverK0AcqRangeLower": "0.6",
                    "OneOverK0AcqRangeUpper": "1.6",
                    "MzAcqRangeLower": "100",
                    "MzAcqRangeUpper": "1700",
                    "AcquisitionSoftware": "timsTOF",
                }.items(),
                columns=["Key", "Value"],
            ),
            "Frames": pd.DataFrame(
                {
                    "Id": frame_ids,
                    "Time": frame_ids * 0.1,
                    "Polarity": "+",
                    "MsMsType": frame_types,
                    "TimsId": np.cumsum([0, *map(len, blocks[:-1])]),
                    "MaxIntensity": 65535,
                    "SummedIntensities": 66000,
                    "NumScans": SCAN_COUNT,
                    "NumPeaks": [len(peaks) for peaks in frame_peaks],
                    "AccumulationTime": 100.0,
                }
            ),
            "PasefFrameMsMsInfo": pd.DataFrame(
                {
                    "Frame": frame_ids[np.array(frame_types) == MS2_DDA_PASEF],
                    "ScanNumBegin": 1,
                    "ScanNumEnd": 3,
                    "IsolationMz": 500.0,
                    "IsolationWidth": 2.0,
                    "CollisionEnergy": 30.0,
                    "Precursor": 1,
                }
            ),
            "Precursors": pd.DataFrame({"Id": [1], "Parent": [1]}),
        }
        with closing(sqlite3.connect(folder / "analysis.tdf")) as connection:
            for name, table in tables.items():
                table.to_sql(name, connection, index=False)
        return str(folder)

    return write


def _events_per_frame(data):
    frame_starts = data.push_indptr[:: data.scan_max_index]
    return [
        list(zip(data.tof_indices[start:stop], data.intensity_values[start:stop]))
        for start, stop in zip(frame_starts[:-1], frame_starts[1:])
    ]


def test_events_are_assigned_to_their_frames(write_d_folder):
    data = TimsTOFBase(write_d_folder([MS1, MS2_DDA_PASEF]))

    assert _events_per_frame(data) == [
        [],
        [(10, 100), (20, 200), (30, 300), (5, 65535)],
        [(11, 101), (20, 200), (31, 300), (5, 65535)],
    ]
