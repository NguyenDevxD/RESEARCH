"""Production G-code sinks for 3D printer firmware / host APIs.

Supports the three standard FDM deployment topologies with zero mandatory third-party
HTTP dependencies (uses ``urllib.request`` from the standard library):

1. **Klipper / Moonraker** (Mainsail / Fluidd / Sonic Pad / Creality K1 / Voron):
   ``POST <base_url>/printer/gcode/script`` with JSON ``{"script": gcode}``.
2. **OctoPrint** (Marlin / Prusa / Ender with Raspberry Pi):
   ``POST <base_url>/api/printer/command`` with header ``X-Api-Key`` and JSON
   ``{"commands": [gcode]}``.
3. **Direct USB Serial** (Marlin / RepRap connected straight to PC / Jetson):
   Requires ``pyserial`` (``pip install pyserial``), writes ``<gcode>\\n`` and
   waits for ``ok``.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional


class DryRunSink:
    """Logs emitted G-code without touching hardware (safe for shadow testing)."""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.history: List[str] = []

    def __call__(self, gcode: str) -> None:
        self.history.append(gcode)
        if self.verbose:
            print(f"[DRY-RUN GCODE {time.strftime('%H:%M:%S')}] {gcode}")


class MoonrakerSink:
    """Send G-code to Klipper via Moonraker REST API."""

    def __init__(self, base_url: str = "http://127.0.0.1:7125", api_key: Optional[str] = None,
                 timeout: float = 2.0):
        self.endpoint = base_url.rstrip("/") + "/printer/gcode/script"
        self.api_key = api_key
        self.timeout = float(timeout)

    def __call__(self, gcode: str) -> None:
        payload = json.dumps({"script": gcode}).encode("utf-8")
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["X-Api-Key"] = self.api_key
        req = urllib.request.Request(self.endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"Moonraker HTTP {resp.status} for {gcode!r}")


class OctoPrintSink:
    """Send G-code to OctoPrint REST API."""

    def __init__(self, base_url: str = "http://127.0.0.1:5000", api_key: str = "",
                 timeout: float = 2.0):
        if not api_key:
            raise ValueError("OctoPrintSink requires a non-empty api_key")
        self.endpoint = base_url.rstrip("/") + "/api/printer/command"
        self.api_key = api_key
        self.timeout = float(timeout)

    def __call__(self, gcode: str) -> None:
        payload = json.dumps({"commands": [gcode]}).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "X-Api-Key": self.api_key,
        }
        req = urllib.request.Request(self.endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            if resp.status >= 400:
                raise RuntimeError(f"OctoPrint HTTP {resp.status} for {gcode!r}")


class SerialGCodeSink:
    """Send G-code directly over a USB serial port (Marlin / Prusa / RepRap)."""

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 2.0,
                 startup_wait: float = 2.0):
        try:
            import serial  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Install pyserial (`pip install pyserial`) to use SerialGCodeSink") from exc
        self._ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)
        if startup_wait > 0:
            time.sleep(startup_wait)
            self._ser.reset_input_buffer()

    def __call__(self, gcode: str) -> None:
        line = (gcode.strip() + "\n").encode("ascii")
        self._ser.write(line)
        self._ser.flush()
        deadline = time.monotonic() + (self._ser.timeout or 2.0)
        while time.monotonic() < deadline:
            resp = self._ser.readline().decode("utf-8", errors="ignore").strip().lower()
            if resp.startswith("ok"):
                return
            if "error" in resp:
                raise RuntimeError(f"Printer serial error for {gcode!r}: {resp}")

    def close(self) -> None:
        if self._ser and self._ser.is_open:
            self._ser.close()
