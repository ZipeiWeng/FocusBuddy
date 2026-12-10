"""Read-only Media Foundation device names; never activate a camera."""
import ctypes as c
from ctypes import wintypes as w
import json
import uuid

class GUID(c.Structure):
    _fields_ = [("data", c.c_ubyte * 16)]
    def __init__(self, text):
        super().__init__()
        self.data[:] = uuid.UUID(text).bytes_le

def check(hr):
    if hr < 0:
        raise OSError(f"HRESULT 0x{hr & 0xffffffff:08x}")

def method(ptr, index, result, *types):
    table = c.cast(ptr, c.POINTER(c.POINTER(c.c_void_p))).contents
    return c.WINFUNCTYPE(result, c.c_void_p, *types)(table[index])

ole = c.WinDLL("ole32")
mfplat = c.WinDLL("mfplat")
mf = c.WinDLL("mf")
ole.CoTaskMemFree.argtypes = [c.c_void_p]
check(ole.CoInitializeEx(None, 0))
check(mfplat.MFStartup(0x00020070, 1))
attributes = c.c_void_p()
devices = c.POINTER(c.c_void_p)()
count = w.ULONG()
try:
    check(mfplat.MFCreateAttributes(c.byref(attributes), 1))
    kind = GUID("c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3")
    video = GUID("8ac3587a-4ae7-42d8-99e0-0a6013eef90f")
    check(method(attributes, 24, c.c_long, c.POINTER(GUID), c.POINTER(GUID))(
        attributes, c.byref(kind), c.byref(video)))
    check(mf.MFEnumDeviceSources(attributes, c.byref(devices), c.byref(count)))
    friendly = GUID("60d0e559-52f8-4fa2-bbce-acdb34a8ec01")
    for index in range(count.value):
        device = devices[index]
        name = c.c_void_p()
        length = w.ULONG()
        try:
            check(method(device, 13, c.c_long, c.POINTER(GUID), c.POINTER(c.c_void_p), c.POINTER(w.ULONG))(
                device, c.byref(friendly), c.byref(name), c.byref(length)))
            print(json.dumps({"backend": "MSMF", "index": index, "name": c.wstring_at(name, length.value)}))
        finally:
            if name: ole.CoTaskMemFree(name)
            method(device, 2, w.ULONG)(device)
finally:
    if devices: ole.CoTaskMemFree(devices)
    if attributes: method(attributes, 2, w.ULONG)(attributes)
    mfplat.MFShutdown()
    ole.CoUninitialize()
