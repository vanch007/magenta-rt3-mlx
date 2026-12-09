"""Unified macOS + MLX process memory and swap telemetry sampler.

Mirrors the Darwin libproc (proc_pid_rusage + host_statistics64) and MLX
peak-memory counters used in yue2-mlx so both YuE2-MLX and MRT3 are measured
with identical RSS, physical footprint, swap-out, and Metal GPU peak semantics.
"""
from __future__ import annotations

import ctypes
import math
import os
import platform
import sys
import threading
import time
from typing import Any

import psutil

GIB = 2**30
GB = 10**9
MIB = 2**20


class _RUsageInfoV4(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time",
            "system_time",
            "pkg_idle_wkups",
            "interrupt_wkups",
            "pageins",
            "wired_size",
            "resident_size",
            "phys_footprint",
            "proc_start_abstime",
            "proc_exit_abstime",
            "child_user_time",
            "child_system_time",
            "child_pkg_idle_wkups",
            "child_interrupt_wkups",
            "child_pageins",
            "child_elapsed_abstime",
            "diskio_bytesread",
            "diskio_byteswritten",
            "cpu_time_qos_default",
            "cpu_time_qos_maintenance",
            "cpu_time_qos_background",
            "cpu_time_qos_utility",
            "cpu_time_qos_legacy",
            "cpu_time_qos_user_initiated",
            "cpu_time_qos_user_interactive",
            "billed_system_time",
            "serviced_system_time",
            "logical_writes",
            "lifetime_max_phys_footprint",
            "instructions",
            "cycles",
            "billed_energy",
            "serviced_energy",
            "interval_max_phys_footprint",
            "runnable_time",
        )
    ]


class _VMStatistics64(ctypes.Structure):
    _fields_ = (
        [(name, ctypes.c_uint32) for name in ("free", "active", "inactive", "wired")]
        + [
            (name, ctypes.c_uint64)
            for name in (
                "zero_fill",
                "reactivations",
                "pageins",
                "pageouts",
                "faults",
                "cow_faults",
                "lookups",
                "hits",
                "purges",
            )
        ]
        + [(name, ctypes.c_uint32) for name in ("purgeable", "speculative")]
        + [
            (name, ctypes.c_uint64)
            for name in ("decompressions", "compressions", "swapins", "swapouts")
        ]
        + [
            (name, ctypes.c_uint32)
            for name in ("compressor", "throttled", "external", "internal")
        ]
        + [(name, ctypes.c_uint64) for name in ("uncompressed", "swapped")]
    )


_IS_DARWIN = platform.system() == "Darwin"
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True) if _IS_DARWIN else None
if _libproc is not None:
    _libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _libproc.proc_pid_rusage.restype = ctypes.c_int
    _system = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
    _system.mach_host_self.restype = ctypes.c_uint32
    _system.host_statistics64.argtypes = (
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    )
    _system.host_statistics64.restype = ctypes.c_int
    _host = _system.mach_host_self()
    _page_bytes = os.sysconf("SC_PAGE_SIZE")
else:
    _system = None
    _host = None
    _page_bytes = 4096


def _darwin_vm_stats() -> dict[str, int]:
    stats = _VMStatistics64()
    count = ctypes.c_uint32(ctypes.sizeof(stats) // 4)
    status = _system.host_statistics64(_host, 4, ctypes.byref(stats), ctypes.byref(count))
    if status:
        return {}
    return {
        "system_swap_in_bytes": int(stats.swapins * _page_bytes),
        "system_swap_out_bytes": int(stats.swapouts * _page_bytes),
        "system_free_bytes": int(stats.free * _page_bytes),
        "system_wired_bytes": int(stats.wired * _page_bytes),
        "system_compressor_bytes": int(stats.compressor * _page_bytes),
    }


def memory_snapshot() -> dict[str, Any]:
    """Capture a single synchronous snapshot of process RSS, footprint, and MLX GPU memory."""
    proc = psutil.Process()
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    snap: dict[str, Any] = {
        "rss_bytes": int(proc.memory_info().rss),
        "system_available_bytes": int(vm.available),
        "system_total_bytes": int(vm.total),
        "system_swap_used_bytes": int(swap.used),
        "system_swap_in_bytes": int(swap.sin),
        "system_swap_out_bytes": int(swap.sout),
    }
    if _libproc is not None:
        snap.update(_darwin_vm_stats())
        usage = _RUsageInfoV4()
        if _libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(usage)) == 0:
            snap["physical_footprint_bytes"] = int(usage.phys_footprint)
            snap["process_lifetime_peak_footprint_bytes"] = int(
                usage.lifetime_max_phys_footprint
            )
    mx = sys.modules.get("mlx.core")
    mx_spec = getattr(mx, "__spec__", None)
    if mx is not None and mx_spec is not None and not getattr(mx_spec, "_initializing", False):
        try:
            snap["mlx_active_bytes"] = int(mx.get_active_memory())
            snap["mlx_cache_bytes"] = int(mx.get_cache_memory())
            snap["mlx_peak_bytes"] = int(mx.get_peak_memory())
        except Exception:
            pass
    return snap


class ProcessTelemetryMonitor:
    """Background memory/swap sampler for the current benchmark worker process."""

    def __init__(self, interval: float = 0.2) -> None:
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("interval must be finite and positive")
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._start = 0.0

    def _record(self) -> None:
        snap = memory_snapshot()
        snap["elapsed_seconds"] = time.perf_counter() - self._start
        self.samples.append(snap)

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self._record()
            except Exception:
                pass

    def __enter__(self) -> "ProcessTelemetryMonitor":
        self._start = time.perf_counter()
        self._record()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._record()
        return False

    def summary(self) -> dict[str, Any]:
        """Summarize peak RSS, physical footprint, MLX peak memory, and swap deltas."""
        if not self.samples:
            return {}
        byte_keys = sorted({k for s in self.samples for k in s if k.endswith("_bytes")})
        maxima = {k: max(int(s.get(k, 0)) for s in self.samples) for k in byte_keys}
        start_swap_out = int(self.samples[0].get("system_swap_out_bytes", 0))
        end_swap_out = int(self.samples[-1].get("system_swap_out_bytes", 0))
        peak_rss = maxima.get("rss_bytes", 0)
        peak_fp = maxima.get(
            "process_lifetime_peak_footprint_bytes",
            maxima.get("physical_footprint_bytes", 0),
        )
        mlx_peak = maxima.get("mlx_peak_bytes", 0)
        return {
            "num_samples": len(self.samples),
            "peak_rss_bytes": peak_rss,
            "peak_rss_gib": round(peak_rss / GIB, 4),
            "peak_rss_gb": round(peak_rss / GB, 4),
            "peak_physical_footprint_bytes": peak_fp,
            "peak_physical_footprint_gib": round(peak_fp / GIB, 4),
            "peak_physical_footprint_gb": round(peak_fp / GB, 4),
            "mlx_peak_bytes": mlx_peak,
            "mlx_peak_gib": round(mlx_peak / GIB, 4),
            "mlx_peak_gb": round(mlx_peak / GB, 4),
            "mlx_active_max_gib": round(maxima.get("mlx_active_bytes", 0) / GIB, 4),
            "new_swap_out_bytes": max(0, end_swap_out - start_swap_out),
            "sampled_maxima": maxima,
        }
