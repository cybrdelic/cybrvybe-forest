"""Run all 3 CYBRVYBE Forest standalone examples and print a PASS/FAIL summary."""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent
SCRIPTS = [
    "01_micro_grove_4species.py",
    "02_ecology_and_mycelium_map.py",
    "03_forest_camera_tour.py",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Run all CYBRVYBE Forest standalone examples")
    ap.add_argument("--pause", action="store_true", help="Wait for Enter before exiting")
    args = ap.parse_args()

    t_all = time.perf_counter()
    results = []
    for name in SCRIPTS:
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, str(EXAMPLES_DIR / name)], cwd=str(EXAMPLES_DIR))
        results.append((name, proc.returncode == 0, time.perf_counter() - t0))

    print("\n=== CYBRVYBE Forest Examples Summary ===")
    passed = sum(1 for _, ok, _ in results if ok)
    for name, ok, dt in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<34s} {dt:6.2f}s")
    print(f"Total: {passed}/{len(results)} passed in {time.perf_counter()-t_all:.2f}s | Outputs: {EXAMPLES_DIR / 'out'}")

    if args.pause:
        input("\nPress Enter to close...")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
