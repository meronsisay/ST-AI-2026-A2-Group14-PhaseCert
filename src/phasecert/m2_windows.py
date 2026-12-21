"""Windows power and process observations used by the M2 protocol."""

import ctypes
import json
import subprocess
from ctypes import wintypes
from threading import Event, Thread

from .manifest import now


class PowerBlocked(RuntimeError):
    pass


def on_ac():
    status = (ctypes.c_ubyte * 12)()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise ctypes.WinError()
    return status[0] == 1


class Awake:
    def __init__(self):
        self.ready = Event()
        self.stop = Event()
        self.record = {"request": "ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED", "ac_losses": []}
        self.thread = Thread(target=self._watch, name="PhaseCert Windows execution state")

    def _watch(self):
        setter = ctypes.windll.kernel32.SetThreadExecutionState
        setter.argtypes = (wintypes.DWORD,)
        setter.restype = wintypes.DWORD
        previous = 0
        try:
            previous = setter(0x80000003)
            if not previous:
                raise OSError("SetThreadExecutionState failed")
            self.record.update(started_at=now(), previous_execution_state=previous)
            powered = on_ac()
            if not powered:
                self.record["ac_losses"].append(now())
            self.ready.set()
            while not self.stop.wait(1):
                current = on_ac()
                if powered and not current:
                    self.record["ac_losses"].append(now())
                powered = current
        except Exception as error:
            self.record["error"] = str(error)
            self.ready.set()
        finally:
            if previous:
                self.record.update(restored=bool(setter(previous | 0x80000000)), finished_at=now())

    def __enter__(self):
        self.thread.start()
        self.ready.wait()
        try:
            self.check()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def check(self):
        if self.record.get("error") or not self.thread.is_alive():
            raise PowerBlocked(f"Windows wakefulness thread unavailable: {self.record.get('error')}")
        if self.record["ac_losses"] or not on_ac():
            raise PowerBlocked("Windows reported loss of AC power. Resume after reconnecting AC.")

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


class Counters(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (name, ctypes.c_size_t) for name in (
            "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
            "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
            "PagefileUsage", "PeakPagefileUsage")]


def peak_memory(handle):
    get = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
    get.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
    get.restype = wintypes.BOOL
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not get(int(handle), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    if min(counters.PeakWorkingSetSize, counters.PeakPagefileUsage) <= 0:
        raise RuntimeError("Windows returned a zero process-lifetime memory peak")
    return {"peak_working_set_bytes": counters.PeakWorkingSetSize,
            "peak_commit_bytes": counters.PeakPagefileUsage}


def sleep_events(start, finish):
    # Internal ISO timestamps are the only interpolated values.
    script = f"""
$ErrorActionPreference = 'Stop'
$start = [DateTimeOffset]::Parse('{start}').LocalDateTime
$end = [DateTimeOffset]::Parse('{finish}').LocalDateTime
$events = @()
foreach ($provider in @('Microsoft-Windows-Kernel-Power','Microsoft-Windows-Power-Troubleshooter')) {{
  $ids = if ($provider -eq 'Microsoft-Windows-Kernel-Power') {{ @(42,107,506,507) }} else {{ @(1) }}
  try {{
    $events += @(Get-WinEvent -FilterHashtable @{{LogName='System';ProviderName=$provider;Id=$ids;StartTime=$start;EndTime=$end}})
  }} catch {{
    if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') {{ throw }}
  }}
}}
ConvertTo-Json -InputObject @($events | Sort-Object TimeCreated | ForEach-Object {{
  @{{event_id=$_.Id; provider=$_.ProviderName; at=$_.TimeCreated.ToUniversalTime().ToString('o'); record_id=$_.RecordId}}
}}) -Compress
"""
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                            capture_output=True, text=True, timeout=45, check=False)
    if result.returncode:
        raise RuntimeError(f"Windows System event query failed: {result.stderr.strip()}")
    return json.loads(result.stdout)
