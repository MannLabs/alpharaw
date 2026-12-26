# SCIEX ZT Scan (scanning quadrupole DIA)

`alpharaw.sciex_ztscan` converts a ZT Scan acquisition (`.wiff` / `.wiff2` with its `.wiff.scan`) to a **de-summed
HDF** and loads it as `MSData_Base`.

A ZT Scan MS2 spectrum as SCIEX writes it is a moving sum along Q1: every ion appears in several consecutive spectra
(6 on the 2.8 Th / 0.6 Th-step method; the length is measured per file). The converter inverts that sum exactly and
stores the ions of each Q1 step on their own. `peak_df.intensity` of the loaded run is therefore an **ion count**.

## What is and is not in this repository

| part | where it comes from |
|---|---|
| gRPC client, de-summing writer, reader | this repository (`alpharaw/sciex_ztscan`) |
| the API contract (`.proto`) | this repository; the Python stubs are generated from it on first use |
| **the SCIEX data access server** (`Clearcore2.SampleData.DataAccessApi`, a Linux x64 program with its libraries) | **SCIEX, not included** |
| **the licence key for that server** | **SCIEX, not included, never commit it** |

## Setup

1. Install the optional dependencies:

   ```bash
   pip install "alpharaw[ztscan]"
   ```

2. Get the server folder (`Server-linux-x64`) of the SCIEX ZT Scan data access API, e.g. from
   `MannLabs/sciex-ztscan-poc` (`server/Server-linux-x64`), and tell alpharaw where it is:

   ```bash
   export ALPHARAW_ZTSCAN_SERVER_DIR=/path/to/Server-linux-x64
   ```

3. **Put your licence key into the licence file inside that folder.** The file is the one named by the `License`
   entry of `appsettings.json` in the server folder (for the Mann lab copy: `Matthias_Mann.license`). Open it and put
   the key between the `key_data` tags:

   ```xml
   <key_data>
       YOUR-KEY
   </key_data>
   ```

   The file ships with an empty `key_data` element. Without a key the server does not start, and alpharaw stops with a
   message that names the exact file. The key stays on your machine: `*.license` and `Server-linux-x64/` are in
   `.gitignore`, and alpharaw runs the server from a temporary private copy of the folder that it deletes afterwards.

4. Only for a read-only installation (e.g. a container image): generate the gRPC stubs once while the package folder
   can still be written to. Otherwise they are generated on first use, into the package folder or, if that is
   read-only, into a temporary folder in every process.

   ```bash
   python -m alpharaw.sciex_ztscan.client.proto
   ```

The server is a Linux x64 program. On Windows or macOS run it in the Docker container of `MannLabs/sciex-ztscan-poc`
and point alpharaw to it instead of step 2:

```bash
export ALPHARAW_ZTSCAN_HOST=localhost
export ALPHARAW_ZTSCAN_PORT=50051
```

(The raw file path must then be the path as the server sees it.)

## Use

```python
from alpharaw.sciex_ztscan import ZTScanData, convert_wiff_to_desummed_hdf

# convert once (streams to disk, one Q1 position after the other)
hdf = convert_wiff_to_desummed_hdf("run.wiff2", stage_dir="/dev/shm")

# load: a de-summed HDF, or a .wiff / .wiff2 (converted first, the HDF is reused when it exists)
ms = ZTScanData()
ms.import_raw(hdf)
ms.spectrum_df    # one row per (cycle, Q1 step), acquisition order
ms.peak_df        # mz, intensity (ions)
ms.ztscan         # box_length, ion_cps_ms2, step_time_s, cps_per_ion_true, ...
```

### Speed: copy the raw files to fast local storage

The vendor API reads the `.wiff.scan` in a scattered order (the file is stored cycle by cycle, the converter asks
Q1 position by Q1 position). On network storage every such read waits. Measured on a 38 GB scan file
(H032_E384 A2, 32 CPUs):

| raw files read from | conversion |
|---|---|
| a parallel file system, directly | about 4 h |
| a RAM disk (`stage_dir="/dev/shm"`) | 4.5 min |

`stage_dir` (or `ALPHARAW_ZTSCAN_STAGE_DIR`) copies the raw files there for the conversion and removes the copy
afterwards. It needs as much room as the raw files - memory, in the case of a RAM disk.

## Things to know about the data

- **A Q1 step is labelled 0.6 Th wide but transmits about 2.8 Th.** `isolation_lower_mz` / `isolation_upper_mz` are
  the labels of the file. Where a given m/z is transmitted has to be calibrated on each run (it drifts with retention
  time and bends slightly with m/z); that is left to the consumer.
- **Counting ceiling.** SCIEX' values are capped at 255 counts per time bin; the de-summed profile of a clipped moving
  sum is ragged (255, 255, 255, 0). Strong peaks are affected.
- **MS1 survey scans** are stored unchanged (vendor intensities in cps) and loaded only with `ZTScanData(load_ms1=True)`.

## Provenance

Client and de-summing writer are taken from `MannLabs/sciex-ztscan-poc`, branch `ztscan-desum`, with two speed
changes (sort key prepared in the fetch threads; the de-summing merge in one linear pass). On H032_E384 A2 the
output of this version is bit-identical to the output of the unchanged client (2,759,531,960 peaks compared).
