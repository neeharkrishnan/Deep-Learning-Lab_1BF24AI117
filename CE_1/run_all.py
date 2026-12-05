"""Execute the lab scripts sequentially and preserve successful outputs."""
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    scripts = sorted((root / "experiments").glob("[0-9][0-9]_*.py"))
    if sys.argv[1:] in (["--help"], ["-h"]):
        return subprocess.call([sys.executable, str(scripts[0]), "--help"])
    failed = []
    for script in scripts:
        print(f"\nRunning {script.name}", flush=True)
        if subprocess.call([sys.executable, str(script), *sys.argv[1:]]) != 0:
            failed.append(script.name)
    if failed:
        print("Failed experiments:", ", ".join(failed), file=sys.stderr)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
