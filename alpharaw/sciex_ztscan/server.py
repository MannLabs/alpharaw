"""Start and stop the SCIEX data access server that the ZT Scan reader talks to.

The server is SCIEX software (a self-contained .NET program, ``Clearcore2.SampleData.DataAccessApi``) and is NOT part
of alpharaw: neither its binaries nor its licence are in this repository. Point alpharaw to a folder that holds them,
see ``docs/sciex_ztscan.md``:

    export ALPHARAW_ZTSCAN_SERVER_DIR=/path/to/Server-linux-x64

and put the licence key into the licence file inside that folder before the first use (``check_license`` says where).

A running server elsewhere (e.g. the Docker container of MannLabs/sciex-ztscan-poc) can be used instead with
``ALPHARAW_ZTSCAN_HOST`` / ``ALPHARAW_ZTSCAN_PORT``; nothing is started then.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import tempfile
import time

SERVER_DIR_ENV = "ALPHARAW_ZTSCAN_SERVER_DIR"
HOST_ENV = "ALPHARAW_ZTSCAN_HOST"
PORT_ENV = "ALPHARAW_ZTSCAN_PORT"
SERVER_BINARY = "Clearcore2.SampleData.DataAccessApi"
SETTINGS_FILE = "appsettings.json"
DEFAULT_PORT = 50051
START_TIMEOUT_S = 120


class ZTScanServerError(RuntimeError):
    """The SCIEX server could not be found, is not licensed or did not start."""


def server_dir(path: str = None) -> str:
    """The folder holding the SCIEX server, from `path` or the environment."""
    path = path or os.environ.get(SERVER_DIR_ENV)
    if not path:
        raise ZTScanServerError(
            "The SCIEX data access server is needed to read a ZT Scan .wiff / .wiff2 and is not part of alpharaw. "
            f"Set {SERVER_DIR_ENV} to the folder that holds {SERVER_BINARY} (the Server-linux-x64 folder of the SCIEX "
            "ZT Scan API), or pass server_dir=. See docs/sciex_ztscan.md."
        )
    if not os.path.isfile(os.path.join(path, SERVER_BINARY)):
        raise ZTScanServerError(f"{SERVER_BINARY} not found in {path}")
    return path


def license_file(path: str) -> str:
    """The licence file the server will read: the `License` entry of its appsettings.json, in the server folder."""
    with open(os.path.join(path, SETTINGS_FILE)) as f:
        name = json.load(f)["License"]
    return os.path.join(path, name)


def check_license(path: str) -> str:
    """Raise with instructions unless the licence file exists and carries a key. Return the licence file path."""
    lic = license_file(path)
    where = (
        f"The licence key goes into\n    {lic}\nbetween <key_data> and </key_data>, e.g.\n"
        "    <key_data>\n        YOUR-KEY\n    </key_data>\n"
        "The key is issued by SCIEX for the ZT Scan data access API; it is not distributed with alpharaw and must "
        "never be committed to a repository."
    )
    if not os.path.isfile(lic):
        raise ZTScanServerError(f"No licence file for the SCIEX server. {where}")
    with open(lic) as f:
        m = re.search(r"<key_data>(.*?)</key_data>", f.read(), flags=re.S)
    if m is None or not m.group(1).strip():
        raise ZTScanServerError(f"The licence file of the SCIEX server holds no key. {where}")
    return lic


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_open(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex((host, port)) == 0


class ZTScanServer:
    """Context manager around one SCIEX server process.

    The server keeps its settings and its licence next to its binary, so it is run from a private copy of its folder
    (in `work_dir`, by default a temporary folder) with a free port written into that copy's appsettings.json. Several
    conversions can then run on one machine, and the original folder is only read.

    >>> with ZTScanServer() as srv:
    ...     client = SciexClient(host=srv.host, port=srv.port)
    """

    def __init__(self, server_dir_path: str = None, port: int = None, work_dir: str = None, log_path: str = None):
        self.host = os.environ.get(HOST_ENV)
        self.port = int(os.environ.get(PORT_ENV, DEFAULT_PORT)) if self.host else port
        self._external = self.host is not None
        self._server_dir = None if self._external else server_dir(server_dir_path)
        self._work_dir = work_dir
        self._log_path = log_path
        self._tmp = None
        self._process = None
        self._log = None

    def __enter__(self):
        if self._external:
            if not _port_open(self.host, self.port):
                raise ZTScanServerError(f"No SCIEX server answers at {self.host}:{self.port} ({HOST_ENV} / {PORT_ENV})")
            return self
        check_license(self._server_dir)
        self.host = "localhost"
        self.port = self.port or _free_port()
        self._tmp = tempfile.mkdtemp(prefix="alpharaw_ztscan_server_", dir=self._work_dir)
        run_dir = os.path.join(self._tmp, "server")
        shutil.copytree(self._server_dir, run_dir)
        settings = os.path.join(run_dir, SETTINGS_FILE)
        with open(settings) as f:
            cfg = json.load(f)
        cfg["Port"] = str(self.port)
        with open(settings, "w") as f:
            json.dump(cfg, f, indent=2)
        binary = os.path.join(run_dir, SERVER_BINARY)
        os.chmod(binary, 0o755)
        self._log = open(self._log_path or os.path.join(self._tmp, "server.log"), "w")
        self._process = subprocess.Popen([binary, "--console"], cwd=run_dir, stdout=self._log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while not _port_open(self.host, self.port):
            if self._process.poll() is not None:
                self._cleanup()
                raise ZTScanServerError(
                    f"The SCIEX server stopped while starting (exit code {self._process.returncode}); see its log. "
                    "A missing or invalid licence key is the usual cause."
                )
            if time.time() - t0 > START_TIMEOUT_S:
                self._cleanup()
                raise ZTScanServerError(f"The SCIEX server did not open port {self.port} within {START_TIMEOUT_S} s")
            time.sleep(0.5)
        return self

    def _cleanup(self):
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._process.kill()
        if self._log is not None:
            self._log.close()
        if self._tmp is not None:
            # the private copy holds a copy of the licence: it must not stay behind
            shutil.rmtree(self._tmp, ignore_errors=True)

    def __exit__(self, *exc):
        self._cleanup()
        return False
