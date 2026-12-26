from typing import Tuple

import numpy as np

MZ_ARRAY_ACCESSION = "MS:1000514"
INTENSITY_ARRAY_ACCESSION = "MS:1000515"


def bytes_to_float64_array(data: bytes) -> np.ndarray:
    """Convert binary data to float64 numpy array.

    Equivalent to C# Buffer.BlockCopy with double[] destination.
    """
    return np.frombuffer(data, dtype=np.float64)


def bytes_to_int32_array(data: bytes) -> np.ndarray:
    """Convert binary data to int32 numpy array.

    Equivalent to C# Buffer.BlockCopy with int[] destination.
    """
    return np.frombuffer(data, dtype=np.int32)


def get_mz_intensity_indices(attributes: list) -> Tuple[int, int]:
    """Determine the array indices for mz and intensity data.

    The binary data arrays can be in either order (mz first or intensity first).
    Check the accession codes in attributes to determine the correct order.

    Args:
        attributes: List of ControlledVocabularyParameter objects from the first BinaryData

    Returns:
        Tuple of (mz_index, intensity_index)
    """
    mz_index = 0
    intensity_index = 1

    accessions = [attr.Accession for attr in attributes]

    if MZ_ARRAY_ACCESSION not in accessions:
        mz_index = 1
        intensity_index = 0

    return mz_index, intensity_index
