"""OS camera names and credential-free source labels, without opening cameras."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path, PureWindowsPath
from urllib.parse import urlsplit

_cache: list[dict] | None = None
_lock = threading.Lock()
_SYS_VIDEO = Path("/sys/class/video4linux")

# Enumerate the same DirectShow category/order that OpenCV CAP_DSHOW uses.
# PnP lists and alphabetically sorted camera names do not preserve these indices.
_WINDOWS_DEVICES = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding
Add-Type -TypeDefinition @'
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;
[ComImport, Guid("29840822-5B84-11D0-BD3B-00A0C911CE86"),
 InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ICreateDevEnum {
    [PreserveSig] int CreateClassEnumerator(ref Guid category, out IEnumMoniker result, int flags);
}
[ComImport, Guid("55272A00-42CB-11CE-8135-00AA004BB851"),
 InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPropertyBag {
    [PreserveSig] int Read([MarshalAs(UnmanagedType.LPWStr)] string name,
        [MarshalAs(UnmanagedType.Struct)] out object value, IntPtr errorLog);
    [PreserveSig] int Write([MarshalAs(UnmanagedType.LPWStr)] string name,
        [MarshalAs(UnmanagedType.Struct)] ref object value);
}
public static class SpeculaCameraNames {
    public static string[] List() {
        var names = new List<string>();
        object devices = null;
        IEnumMoniker enumerator = null;
        try {
            devices = Activator.CreateInstance(Type.GetTypeFromCLSID(
                new Guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")));
            var category = new Guid("860BB310-5D01-11D0-BD3B-00A0C911CE86");
            if (((ICreateDevEnum)devices).CreateClassEnumerator(
                    ref category, out enumerator, 0) != 0) return names.ToArray();
            var monikers = new IMoniker[1];
            while (enumerator.Next(1, monikers, IntPtr.Zero) == 0) {
                object bag = null;
                string name = "Local camera " + names.Count;
                try {
                    var bagId = typeof(IPropertyBag).GUID;
                    monikers[0].BindToStorage(null, null, ref bagId, out bag);
                    object value;
                    if (((IPropertyBag)bag).Read("FriendlyName", out value, IntPtr.Zero) == 0
                        && value is string && !String.IsNullOrWhiteSpace((string)value))
                        name = (string)value;
                } catch (COMException) {
                    // Keep the slot when a driver cannot expose its name.
                } finally {
                    if (bag != null) Marshal.ReleaseComObject(bag);
                    Marshal.ReleaseComObject(monikers[0]);
                }
                names.Add(name);
            }
        } finally {
            if (enumerator != null) Marshal.ReleaseComObject(enumerator);
            if (devices != null) Marshal.ReleaseComObject(devices);
        }
        return names.ToArray();
    }
}
'@
ConvertTo-Json -InputObject @([SpeculaCameraNames]::List()) -Compress
"""


def _windows_devices():
    completed = subprocess.run(
        ["powershell.exe", "-NoLogo", "-NoProfile", "-NonInteractive",
         "-Command", _WINDOWS_DEVICES],
        capture_output=True, text=True, encoding="utf-8-sig", timeout=4, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    names = json.loads(completed.stdout)
    if not isinstance(names, list):
        raise ValueError("Invalid camera enumeration")
    return [{"index": index, "source": str(index), "name": str(name), "backend": "dshow"}
            for index, name in enumerate(names)]


def _linux_devices():
    devices = []
    for entry in _SYS_VIDEO.glob("video*"):
        suffix = entry.name.removeprefix("video")
        if not suffix.isdecimal():
            continue
        index = int(suffix)
        try:
            name = (entry / "name").read_text(encoding="utf-8").strip()
        except OSError:
            name = ""
        devices.append({"index": index, "source": str(index),
                        "name": name or f"Local camera {index}", "backend": "v4l2"})
    return sorted(devices, key=lambda device: device["index"])


def get_camera_devices(refresh=False):
    """Return named device indices; enumeration is cached and never captures video."""
    global _cache
    cached = _cache
    if cached is not None and not refresh:
        return [device.copy() for device in cached]
    with _lock:
        # State polling may call this frequently. Refresh only when camera setup
        # explicitly requests discovery, rather than delaying live preview polls.
        if refresh or _cache is None:
            try:
                _cache = (_windows_devices() if sys.platform == "win32" else
                          _linux_devices() if sys.platform.startswith("linux") else [])
            except (OSError, subprocess.SubprocessError, ValueError):
                _cache = []
        return [device.copy() for device in _cache]


def camera_source_name(record, resolved_source=None):
    """Readable source text; URL credentials, query strings and fragments stay private."""
    source = str(record.source if resolved_source is None else resolved_source)
    if record.source_type == "webcam":
        for device in get_camera_devices():
            if device["source"] == source:
                return device["name"]
        return f"Local camera {source}" if source.isdecimal() else "Local camera"
    if record.source_type == "video":
        return PureWindowsPath(source).name or "Video file"
    try:
        url = urlsplit(source)
        if url.scheme.lower() not in {"rtsp", "rtsps", "http", "https"} or not url.hostname:
            return "Network camera"
        host = f"[{url.hostname}]" if ":" in url.hostname else url.hostname
        if url.port is not None:
            host += f":{url.port}"
        return (host + url.path)[:200]
    except ValueError:
        return "Network camera"
