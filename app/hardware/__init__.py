"""Live hardware probe. Uses nvidia-smi and the standard library so it runs before PyTorch."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field


@dataclass
class GpuInfo:
    name: str
    vram_total_mb: int
    vram_free_mb: int
    vram_used_mb: int
    driver_version: str
    compute_capability: str


@dataclass
class HardwareProfile:
    os: str
    cpu: str
    logical_processors: int
    ram_mb: int
    disk_free_gb: float
    gpu: GpuInfo | None
    cuda_toolkit_installed: bool
    wsl_status: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _run(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    raw = completed.stdout or b""
    if b"\x00" in raw[:80]:
        text = raw.decode("utf-16", errors="ignore")
    else:
        text = raw.decode("utf-8", errors="ignore")
    text = text.strip()
    return text or None


def _ram_mb() -> int:
    if platform.system() == "Windows":
        text = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ]
        )
        if text and text.isdigit():
            return int(int(text) / (1024 * 1024))
    try:
        import psutil

        return int(psutil.virtual_memory().total / (1024 * 1024))
    except Exception:
        return 0


def _cpu_name() -> str:
    if platform.system() == "Windows":
        text = _run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).Name",
            ]
        )
        if text:
            return " ".join(text.split())
    return platform.processor() or "unknown"


def query_gpu() -> GpuInfo | None:
    text = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.free,memory.used,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if not text:
        return None
    line = text.splitlines()[0]
    parts = [part.strip() for part in line.split(",")]
    if len(parts) < 6:
        return None
    return GpuInfo(
        name=parts[0],
        vram_total_mb=int(float(parts[1])),
        vram_free_mb=int(float(parts[2])),
        vram_used_mb=int(float(parts[3])),
        driver_version=parts[4],
        compute_capability=parts[5],
    )


def probe(disk_path: str = "C:\\") -> HardwareProfile:
    gpu = query_gpu()
    notes: list[str] = []
    toolkit = shutil.which("nvcc") is not None
    if gpu is None:
        notes.append("nvidia-smi did not return a GPU. CUDA training cannot start.")
    else:
        notes.append("VRAM figures come from nvidia-smi. Windows AdapterRAM is not used.")
        if gpu.vram_free_mb < 4500:
            notes.append(
                f"Only {gpu.vram_free_mb} MiB is free. QLoRA training will be refused until memory is released."
            )
    wsl = _run(["wsl", "-l", "-v"]) or "unavailable"
    usage = shutil.disk_usage(disk_path)
    return HardwareProfile(
        os=platform.platform(),
        cpu=_cpu_name(),
        logical_processors=os_cpu_count(),
        ram_mb=_ram_mb(),
        disk_free_gb=round(usage.free / (1024**3), 2),
        gpu=gpu,
        cuda_toolkit_installed=toolkit,
        wsl_status=wsl,
        notes=notes,
    )


def os_cpu_count() -> int:
    import os

    return os.cpu_count() or 1


def recommend_sequence_length(free_vram_mb: int, configured_max: int) -> int:
    """Lower the configured cap when the card is already tight. Never raise it."""
    if free_vram_mb < 5500:
        allowed = 384
    elif free_vram_mb < 7000:
        allowed = 512
    else:
        allowed = configured_max
    return max(128, min(configured_max, allowed))
