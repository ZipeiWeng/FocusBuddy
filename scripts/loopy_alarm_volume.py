"""Temporarily raise the default Windows playback volume for an alarm."""

from contextlib import ExitStack, contextmanager
import ctypes
from math import isclose
import sys
from threading import Event
from uuid import UUID, uuid4


_HRESULT = ctypes.c_int32
_BOOL = ctypes.c_int32
_POINTER = ctypes.c_void_p
_STDCALL = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
_CLSCTX_ALL = 23
_SAME_LEVEL = 0.0001


class _GUID(ctypes.Structure):
    _fields_ = [
        ("data1", ctypes.c_uint32),
        ("data2", ctypes.c_uint16),
        ("data3", ctypes.c_uint16),
        ("data4", ctypes.c_ubyte * 8),
    ]


def _guid(value):
    return _GUID.from_buffer_copy(UUID(value).bytes_le)


_ENUMERATOR_CLASS = _guid("BCDE0395-E52F-467C-8E3D-C4579291692E")
_ENUMERATOR_IID = _guid("A95664D2-9614-4F35-A746-DE8DB63617E6")
_VOLUME_IID = _guid("5CDF2C82-841E-4546-9722-0CF74078229A")
_CALLBACK_IIDS = {
    bytes(_guid("657804FA-D6AD-4496-8A60-352752AF4F89")),
    bytes(_guid("00000000-0000-0000-C000-000000000046")),
}


def _check(result):
    if result < 0:
        raise OSError(f"Core Audio HRESULT 0x{result & 0xffffffff:08x}")


def _method(interface, slot, result_type, *args):
    vtable = ctypes.cast(interface, ctypes.POINTER(ctypes.POINTER(_POINTER))).contents
    return _STDCALL(result_type, _POINTER, *args)(vtable[slot])


def _call(interface, slot, *arguments):
    types, values = zip(*arguments)
    _check(_method(interface, slot, _HRESULT, *types)(interface, *values))


@contextmanager
def _default_endpoint():
    if sys.platform != "win32":
        raise OSError("Windows Core Audio is unavailable on this platform")
    ole = ctypes.windll.ole32
    ole.CoInitializeEx.argtypes = [_POINTER, ctypes.c_uint32]
    ole.CoInitializeEx.restype = _HRESULT
    ole.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID), _POINTER, ctypes.c_uint32,
        ctypes.POINTER(_GUID), ctypes.POINTER(_POINTER),
    ]
    ole.CoCreateInstance.restype = _HRESULT
    ole.CoUninitialize.argtypes = []
    ole.CoUninitialize.restype = None
    _check(ole.CoInitializeEx(None, 0))  # A multithreaded apartment can receive notifications.

    enumerator, device, volume = _POINTER(), _POINTER(), _POINTER()
    try:
        _check(ole.CoCreateInstance(
            ctypes.byref(_ENUMERATOR_CLASS), None, _CLSCTX_ALL,
            ctypes.byref(_ENUMERATOR_IID), ctypes.byref(enumerator),
        ))
        # IMMDeviceEnumerator::GetDefaultAudioEndpoint(eRender, eMultimedia).
        _call(enumerator, 4, (ctypes.c_int, 0), (ctypes.c_int, 1),
              (ctypes.POINTER(_POINTER), ctypes.byref(device)))
        # IMMDevice::Activate(IAudioEndpointVolume).
        _call(device, 3, (ctypes.POINTER(_GUID), ctypes.byref(_VOLUME_IID)),
              (ctypes.c_uint32, _CLSCTX_ALL), (_POINTER, None),
              (ctypes.POINTER(_POINTER), ctypes.byref(volume)))
        yield volume
    finally:
        for interface in (volume, device, enumerator):
            if interface:
                _method(interface, 2, ctypes.c_uint32)(interface)  # IUnknown::Release.
        ole.CoUninitialize()


def _level(volume):
    value = ctypes.c_float()
    _call(volume, 9, (ctypes.POINTER(ctypes.c_float), ctypes.byref(value)))
    return value.value


def _state(volume):
    muted = _BOOL()
    _call(volume, 15, (ctypes.POINTER(_BOOL), ctypes.byref(muted)))
    return _level(volume), bool(muted.value)


def _set_level(volume, level, token):
    _call(volume, 7, (ctypes.c_float, level), (ctypes.POINTER(_GUID), ctypes.byref(token)))


def _set_mute(volume, mute, token):
    _call(volume, 14, (_BOOL, bool(mute)), (ctypes.POINTER(_GUID), ctypes.byref(token)))


class _VolumeObserver:
    """Record changes originating outside the alarm, even if later reverted."""

    def __init__(self, token):
        self.changed = Event()
        token_bytes = bytes(token)
        self.references = 1

        @_STDCALL(ctypes.c_uint32, _POINTER)
        def add_ref(_):
            self.references += 1
            return self.references

        @_STDCALL(ctypes.c_uint32, _POINTER)
        def release(_):
            self.references -= 1
            return self.references

        @_STDCALL(_HRESULT, _POINTER, ctypes.POINTER(_GUID), ctypes.POINTER(_POINTER))
        def query_interface(this, iid, result):
            if not result:
                return 0x80004003  # E_POINTER
            result[0] = None
            if iid and bytes(iid.contents) in _CALLBACK_IIDS:
                result[0] = this
                add_ref(this)
                return 0
            return 0x80004002  # E_NOINTERFACE

        @_STDCALL(_HRESULT, _POINTER, ctypes.POINTER(_GUID))
        def notify(_, change):
            # AUDIO_VOLUME_NOTIFICATION_DATA starts with guidEventContext.
            if change and bytes(change.contents) != token_bytes:
                self.changed.set()
            return 0

        self._callbacks = (query_interface, add_ref, release, notify)
        self._vtable = (_POINTER * len(self._callbacks))(
            *(ctypes.cast(callback, _POINTER) for callback in self._callbacks),
        )
        self._interface = ctypes.cast(self._vtable, _POINTER)
        self.pointer = ctypes.cast(ctypes.pointer(self._interface), _POINTER)


_unreleased_observers = []


@contextmanager
def _observe(volume, token):
    listener = _VolumeObserver(token)
    _call(volume, 3, (_POINTER, listener.pointer))
    try:
        yield listener.changed
    finally:
        try:
            _call(volume, 4, (_POINTER, listener.pointer))
        except OSError:
            # Keep the callback callable if the driver retains the registration.
            _unreleased_observers.append(listener)


def default_output_state():
    """Return the current (volume fraction, muted) without changing it."""
    try:
        with _default_endpoint() as volume:
            return _state(volume)
    except OSError:
        return None


@contextmanager
def alarm_volume(minimum=0.8):
    """Temporarily raise/unmute playback and respect subsequent volume changes."""
    if not 0.0 <= minimum <= 1.0:
        raise ValueError("minimum must be a volume fraction between 0 and 1")
    token = _GUID.from_buffer_copy(uuid4().bytes_le)
    with ExitStack() as stack:
        try:
            volume = stack.enter_context(_default_endpoint())
            changed = stack.enter_context(_observe(volume, token))
            original_level, original_mute = _state(volume)
        except OSError:
            yield False
            return

        applied_level, applied_mute = original_level, original_mute
        raised = False
        try:
            try:
                if not changed.is_set() and original_level < minimum:
                    _set_level(volume, minimum, token)
                    applied_level = minimum
                    # Some endpoints quantize the value to a hardware volume step.
                    applied_level = _level(volume)
                if not changed.is_set() and original_mute:
                    _set_mute(volume, False, token)
                    applied_mute = False
                level, muted = _state(volume)
                raised = not muted and level >= minimum - _SAME_LEVEL
            except OSError:
                pass
            yield raised
        finally:
            try:
                level, muted = _state(volume)
                if (not changed.is_set() and muted == applied_mute
                        and isclose(level, applied_level, rel_tol=0, abs_tol=_SAME_LEVEL)):
                    if original_mute != muted:
                        _set_mute(volume, original_mute, token)
                    if not changed.is_set() and original_level != applied_level:
                        _set_level(volume, original_level, token)
            except OSError:
                pass
