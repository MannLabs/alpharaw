import os
from dataclasses import dataclass
from typing import Generator, List, Optional, Tuple

import grpc
import numpy as np

from .proto import load_stubs

sciex_pb2, sciex_pb2_grpc = load_stubs()
from .converter import bytes_to_float64_array, bytes_to_int32_array, get_mz_intensity_indices

MAX_MESSAGE_SIZE = 64 * 1024 * 1024  # 64MB
DEFAULT_MAX_N_EXPERIMENTS = -1


@dataclass
class ExperimentInfo:
    """Information about an experiment."""
    id: str
    sample_id: str
    ms_level: int
    is_positive_polarity: bool
    is_centroided: bool
    scan_type: str
    q1_mass_range_start: float
    q1_mass_range_end: float
    isolation_window_target: Optional[float] = None
    isolation_window_lower: Optional[float] = None
    isolation_window_upper: Optional[float] = None


@dataclass
class SpectrumData:
    """Data for a single spectrum."""
    id: str
    experiment_id: str
    sample_id: str
    scan_start_time: float
    mz: np.ndarray
    intensity: np.ndarray
    precursor_isolation_target: Optional[float] = None
    precursor_isolation_lower: Optional[float] = None
    precursor_isolation_upper: Optional[float] = None


class SciexClient:
    """gRPC client for SCIEX data access."""

    def __init__(self, host: str = "localhost", port: int = 50051):
        self._host = host
        self._port = port
        self._channel: Optional[grpc.Channel] = None
        self._stub: Optional[sciex_pb2_grpc.DataProviderStub] = None
        self._source_file: Optional[sciex_pb2.SourceFile] = None

    def connect(self, timeout: float = 30.0) -> None:
        """Create insecure gRPC channel and stub, waiting for server to be ready."""
        import time as _time

        options = [
            ("grpc.max_receive_message_length", MAX_MESSAGE_SIZE),
        ]
        self._channel = grpc.insecure_channel(
            f"{self._host}:{self._port}",
            options=options,
        )
        self._stub = sciex_pb2_grpc.DataProviderStub(self._channel)

        # Wait for the channel to be ready
        deadline = _time.time() + timeout
        while True:
            try:
                grpc.channel_ready_future(self._channel).result(timeout=2)
                break
            except grpc.FutureTimeoutError:
                if _time.time() >= deadline:
                    raise TimeoutError(
                        f"Server at {self._host}:{self._port} not ready after {timeout}s"
                    )
                print(f"Waiting for server at {self._host}:{self._port}...")

    def get_sample_id(self, wiff_path: str) -> str:
        """Get the first sample ID from a WIFF file.

        Args:
            wiff_path: Absolute path to the WIFF file on the server

        Returns:
            Sample ID string
        """
        request = sciex_pb2.ListSamplesRequest(
            AbsolutePathToWiffFile=wiff_path,
            SkipCorrupted=True,
        )

        samples = list(self._stub.GetSamplesDescriptions(request))
        if not samples:
            raise ValueError(f"No samples found in {wiff_path}")

        sample = samples[0]
        if sample.Sources:
            self._source_file = sample.Sources[0]

        return sample.Id

    def get_experiments(self, sample_id: str) -> List[ExperimentInfo]:
        """Get all experiments for a sample.

        Args:
            sample_id: Sample ID from get_sample_id

        Returns:
            List of ExperimentInfo objects
        """
        max_n_experiments_str = os.environ.get("MAX_N_EXPERIMENTS")
        max_n_experiments = -1
        if max_n_experiments_str:
            try:
                max_n_experiments = int(max_n_experiments_str)
            except ValueError:
                pass

        request = sciex_pb2.GetExperimentsRequest(
            SampleId=sample_id,
            ReadDetailedParameters=False,
        )

        experiments = []
        for exp in self._stub.GetExperiments(request):
            if max_n_experiments != -1 and len(experiments) >= max_n_experiments:
                continue
            q1_start = 0.0
            q1_end = 0.0

            if exp.MassRanges:
                mass_range = exp.MassRanges[0]
                if mass_range.SelectionWindow:
                    q1_start = mass_range.SelectionWindow.Start
                    q1_end = mass_range.SelectionWindow.End

            iso_target = None
            iso_lower = None
            iso_upper = None
            if exp.MassRanges and exp.MassRanges[0].IsolationWindow:
                iso_window = exp.MassRanges[0].IsolationWindow
                if iso_window.Start > 0 or iso_window.End > 0:
                    iso_target = (iso_window.Start + iso_window.End) / 2
                    iso_lower = iso_window.Start
                    iso_upper = iso_window.End

            experiments.append(ExperimentInfo(
                id=exp.Id,
                sample_id=exp.SampleId,
                ms_level=exp.MsLevel,
                is_positive_polarity=exp.IsPositivePolarityScan,
                is_centroided=exp.IsDataInCentroidFormat,
                scan_type=exp.ScanType,
                q1_mass_range_start=q1_start,
                q1_mass_range_end=q1_end,
                isolation_window_target=iso_target,
                isolation_window_lower=iso_lower,
                isolation_window_upper=iso_upper,
            ))

        return experiments

    def get_experiment_cycles(
        self, sample_id: str, experiment_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Get retention times and cycle IDs for an experiment.

        Args:
            sample_id: Sample ID
            experiment_id: Experiment ID

        Returns:
            Tuple of (retention_times, cycle_ids) as numpy arrays
        """
        request = sciex_pb2.GetExperimentCyclesRequest(
            SampleId=sample_id,
            ExperimentId=experiment_id,
        )

        response = self._stub.GetExperimentCycles(request)

        if len(response.Data) < 2:
            return np.array([]), np.array([])

        retention_times = bytes_to_float64_array(response.Data[0].Values)
        cycle_ids = bytes_to_int32_array(response.Data[1].Values)

        return retention_times, cycle_ids

    def get_spectra(
        self,
        sample_id: str,
        experiment_id: str,
        time_start: float = 0.0,
        time_end: float = 0.0,
        convert_to_centroid: bool = False,
    ) -> Generator[SpectrumData, None, None]:
        """Stream spectra for an experiment.

        Args:
            sample_id: Sample ID
            experiment_id: Experiment ID
            time_start: Optional time range start
            time_end: Optional time range end
            convert_to_centroid: Whether to convert to centroid format

        Yields:
            SpectrumData objects
        """
        if time_end <= 0:
            time_end = float("inf")

        request = sciex_pb2.GetSpectraRequest(
            SampleId=sample_id,
            ExperimentId=experiment_id,
            Range=sciex_pb2.TimeRange(Start=time_start, End=time_end),
            ConvertToCentroid=convert_to_centroid,
            AddFramingZeros=0,
            OverrideAddFramingZerosDefaultValue=True,
        )

        mz_idx = None
        intensity_idx = None

        for spectrum in self._stub.GetSpectra(request):
            if len(spectrum.Data) < 2:
                continue

            if mz_idx is None:
                mz_idx, intensity_idx = get_mz_intensity_indices(spectrum.Data[0].Attributes)

            mz = bytes_to_float64_array(spectrum.Data[mz_idx].Values)
            intensity = bytes_to_float64_array(spectrum.Data[intensity_idx].Values)

            precursor_target = None
            precursor_lower = None
            precursor_upper = None

            if spectrum.Precursor and spectrum.Precursor.IsolationWindow:
                iso = spectrum.Precursor.IsolationWindow
                if iso.IsolationWindowTarget > 0:
                    precursor_target = iso.IsolationWindowTarget
                    precursor_lower = iso.IsolationWindowTarget - iso.LowerOffset
                    precursor_upper = iso.IsolationWindowTarget + iso.UpperOffset

            yield SpectrumData(
                id=spectrum.Id,
                experiment_id=spectrum.ExperimentId,
                sample_id=spectrum.SampleId,
                scan_start_time=spectrum.ScanStartTime,
                mz=mz,
                intensity=intensity,
                precursor_isolation_target=precursor_target,
                precursor_isolation_lower=precursor_lower,
                precursor_isolation_upper=precursor_upper,
            )

    def close(self) -> None:
        """Close the file on server and shutdown channel."""
        if self._stub and self._source_file:
            self._stub.CloseFile(self._source_file)

        if self._channel:
            self._channel.close()
            self._channel = None
            self._stub = None

    def __enter__(self) -> "SciexClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
