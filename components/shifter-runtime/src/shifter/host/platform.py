"""Host identity for binary compatibility, independent of device capability."""

import platform

_PROCESSORS = {"amd64": "x86_64", "arm64": "aarch64"}


def matches_host(requirements, host=None):
    if host is None:
        host = {"system": platform.system(), "processor": platform.machine()}
    for field in ("system", "processor"):
        wanted = str(requirements.get(field, "")).lower()
        actual = str(host.get(field, "")).lower()
        if field == "processor":
            wanted = _PROCESSORS.get(wanted, wanted)
            actual = _PROCESSORS.get(actual, actual)
        if wanted and wanted != actual:
            return False
    return True
