"""SCIEX ZT Scan (scanning quadrupole DIA) support: conversion of .wiff / .wiff2 to de-summed HDF and a reader.

    from alpharaw.sciex_ztscan import ZTScanData, convert_wiff_to_desummed_hdf

Needs the optional dependencies (``pip install "alpharaw[ztscan]"``) and, for converting, the SCIEX data access server
with its licence key - neither is part of alpharaw. See ``docs/sciex_ztscan.md``.
"""

from .convert import convert_wiff_to_desummed_hdf
from .reader import ZTScanData, register_readers

__all__ = ["ZTScanData", "convert_wiff_to_desummed_hdf", "register_readers"]
