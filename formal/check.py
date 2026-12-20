"""Check the Lean source using an existing, already-built Mathlib project."""
from pathlib import Path
import argparse
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--mathlib-project", type=Path, required=True)
args = parser.parse_args()
here = Path(__file__).resolve().parent
source = here / "MemoryMatching.lean"
version = subprocess.run(
    ["lake", "env", "lean", "--version"], cwd=args.mathlib_project,
    text=True, capture_output=True, timeout=60,
)
checked = subprocess.run(
    ["lake", "env", "lean", str(source)], cwd=args.mathlib_project,
    text=True, capture_output=True, timeout=120,
)
log = (
    "Command (from an existing Mathlib project):\n"
    'lake env lean "$PROJECT_ROOT/formal/MemoryMatching.lean"\n\n'
    + version.stdout + version.stderr + "\n"
    + checked.stdout + checked.stderr
    + f"\nLean exit code: {checked.returncode}\n"
    + "Scope: seven algebra/calculus certificates, not the full probabilistic theorem.\n"
)
(here / "check.log").write_text(log)
print(log, end="")
raise SystemExit(checked.returncode)
