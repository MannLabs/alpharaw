"""gRPC client of the SCIEX ZT Scan data access API and the writers built on it.

Taken from MannLabs/sciex-ztscan-poc (branch ``ztscan-desum``, python_client/sciex_client) with the two speed changes
that were verified bit-identical on H032_E384 A2 (2026-11-28): the sort key is prepared in the fetch threads and the
de-summing merges its three sorted vectors in one linear pass (``desum_writer._merge3``).
"""
