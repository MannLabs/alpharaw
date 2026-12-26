"""SCIEX ZT Scan (scanning quadrupole DIA) support: conversion of .wiff / .wiff2 to de-summed HDF and a reader.

    from alpharaw.sciex_ztscan import ZTScanData, convert_wiff_to_desummed_hdf

Needs the optional dependencies (``pip install "alpharaw[ztscan]"``) and, for converting, the SCIEX data access server
with its licence key - neither is part of alpharaw. See ``docs/sciex_ztscan.md``.
"""

from .convert import convert_wiff_to_desummed_hdf, convert_wiff_to_vendor_hdf
from .dia import SciexApiData, is_vendor_api_hdf
from .reader import ZTScanData, register_readers

__all__ = [
    "SciexApiData",
    "ZTScanData",
    "convert_wiff_to_desummed_hdf",
    "convert_wiff_to_vendor_hdf",
    "is_vendor_api_hdf",
    "register_readers",
]
