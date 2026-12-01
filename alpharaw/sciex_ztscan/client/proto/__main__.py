"""``python -m alpharaw.sciex_ztscan.client.proto``: generate the gRPC stubs beside the .proto file."""

from . import _HERE, generate_stubs

generate_stubs()
print(f"stubs written to {_HERE}")
