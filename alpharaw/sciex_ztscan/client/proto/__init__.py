"""gRPC stubs of the SCIEX data access API.

The stubs are generated from ``Clearcore2.SampleData.Grpc.Contracts.proto`` (shipped beside this file) the first time
they are needed and written next to it as ``sciex_pb2.py`` / ``sciex_pb2_grpc.py``. Generating needs ``grpcio-tools``
(``pip install "alpharaw[ztscan]"``). To generate them ahead of time, e.g. when the package folder is read-only:

    python -m alpharaw.sciex_ztscan.client.proto
"""

import importlib
import os
import re
import shutil
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROTO = "Clearcore2.SampleData.Grpc.Contracts.proto"


def generate_stubs(out_dir: str = _HERE) -> None:
    """Generate ``sciex_pb2.py`` and ``sciex_pb2_grpc.py`` into `out_dir`."""
    try:
        from grpc_tools import protoc
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "The ZT Scan reader needs the gRPC stubs of the SCIEX API, and generating them needs grpcio-tools: "
            'pip install "alpharaw[ztscan]"'
        ) from e
    # the proto imports google/protobuf/*.proto, which grpcio-tools ships in its own folder
    import grpc_tools

    well_known_protos = os.path.join(os.path.dirname(grpc_tools.__file__), "_proto")
    with tempfile.TemporaryDirectory() as tmp:
        rc = protoc.main(
            [
                "protoc",
                f"-I{_HERE}",
                f"-I{well_known_protos}",
                f"--python_out={tmp}",
                f"--grpc_python_out={tmp}",
                os.path.join(_HERE, _PROTO),
            ]
        )
        if rc != 0:
            raise RuntimeError(f"protoc failed on {_PROTO} (exit code {rc})")
        nested = os.path.join(tmp, "Clearcore2", "SampleData", "Grpc")
        shutil.copy(
            os.path.join(nested, "Contracts_pb2.py"),
            os.path.join(out_dir, "sciex_pb2.py"),
        )
        with open(os.path.join(nested, "Contracts_pb2_grpc.py")) as f:
            grpc_src = f.read()
        # the generated module imports its messages by the proto package path; here they live beside it
        grpc_src = re.sub(
            r"from Clearcore2\.SampleData\.Grpc import Contracts_pb2 as",
            "from . import sciex_pb2 as",
            grpc_src,
        )
        with open(os.path.join(out_dir, "sciex_pb2_grpc.py"), "w") as f:
            f.write(grpc_src)


_FALLBACK_PACKAGE = "alpharaw_sciex_ztscan_stubs"


def load_stubs():
    """Return ``(sciex_pb2, sciex_pb2_grpc)``, generating them first if they are not there yet.

    They are written beside this file. Where that folder cannot be written to (a read-only installation, e.g. inside a
    container image) they are generated into a temporary folder for this process instead - generate them once at
    installation time (``python -m alpharaw.sciex_ztscan.client.proto``) to avoid that.
    """
    if not os.path.exists(os.path.join(_HERE, "sciex_pb2.py")):
        try:
            generate_stubs()
        except OSError:
            import sys

            if _FALLBACK_PACKAGE not in sys.modules:
                tmp = tempfile.mkdtemp(prefix="alpharaw_ztscan_stubs_")
                package_dir = os.path.join(tmp, _FALLBACK_PACKAGE)
                os.mkdir(package_dir)
                open(os.path.join(package_dir, "__init__.py"), "w").close()
                generate_stubs(package_dir)
                sys.path.insert(0, tmp)
            return (
                importlib.import_module(f"{_FALLBACK_PACKAGE}.sciex_pb2"),
                importlib.import_module(f"{_FALLBACK_PACKAGE}.sciex_pb2_grpc"),
            )
    return (
        importlib.import_module(".sciex_pb2", __name__),
        importlib.import_module(".sciex_pb2_grpc", __name__),
    )

