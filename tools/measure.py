"""Measure a child process and system-wide NVIDIA memory, without saving its arguments."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time


def gpu():
    tool = shutil.which("nvidia-smi")
    if not tool:
        return None
    try:
        response = subprocess.run(
            [tool, "--query-gpu=uuid,memory.used,memory.total", "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=3,
        )
        return {
            uuid: {"used_mib": int(used), "total_mib": int(total)}
            for uuid, used, total in (map(str.strip, line.split(",")) for line in response.stdout.splitlines())
        }
    except (ValueError, OSError, subprocess.SubprocessError):
        return None


def main():
    import psutil
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.output.exists():
        parser.error("provide a command and a new output file")
    baseline = gpu() or {}
    peak = {key: data["used_mib"] for key, data in baseline.items()}
    memory = psutil.virtual_memory()
    peak_rss = 0
    peak_system = memory.total - memory.available
    samples = 0
    started = time.monotonic()
    with subprocess.Popen(command) as child:
        while child.poll() is None:
            try:
                process = psutil.Process(child.pid)
                total = 0
                for item in [process, *process.children(recursive=True)]:
                    try:
                        total += item.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                peak_rss = max(total, peak_rss)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            current = psutil.virtual_memory()
            peak_system = max(peak_system, current.total - current.available)
            for key, data in (gpu() or {}).items():
                peak[key] = max(peak.get(key, 0), data["used_mib"])
            samples += 1
            time.sleep(0.5)
        elapsed = time.monotonic() - started
    result = {
        "elapsed_wall_seconds_sampled": round(elapsed, 3), "exit_code": child.returncode,
        "samples": samples, "sleep_between_samples_seconds": 0.5,
        "process_tree_peak_rss_mib": round(peak_rss / 1024**2, 2),
        "system_ram_total_mib": round(memory.total / 1024**2, 2),
        "system_ram_baseline_used_mib": round((memory.total - memory.available) / 1024**2, 2),
        "system_ram_peak_used_mib": round(peak_system / 1024**2, 2),
        "gpu_memory": [
            {"total_mib": data["total_mib"], "baseline_used_mib": data["used_mib"],
             "system_peak_used_mib": peak[key]}
            for key, data in baseline.items()
        ],
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
