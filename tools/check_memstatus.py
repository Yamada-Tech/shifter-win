"""Print GlobalMemoryStatusEx values, the Windows equivalent of /proc/meminfo."""

import ctypes


class MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


def main():
    status = MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    print("GlobalMemoryStatusEx returns", ok)
    gib = 2 ** 30
    print(f"ullTotalPhys     = {status.ullTotalPhys / gib:.1f} GiB")
    print(f"ullAvailPhys     = {status.ullAvailPhys / gib:.1f} GiB")
    print(f"ullAvailPageFile = {status.ullAvailPageFile / gib:.1f} GiB")


if __name__ == "__main__":
    main()
