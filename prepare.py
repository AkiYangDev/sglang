"""Generate native AISBench configs and exact-length inputs. Does not send requests."""
from pathlib import Path
from runpy import run_path
import sys
root=Path(__file__).resolve().parent
if Path.cwd()!=root:
    raise SystemExit("Run this command from the extracted benchmark directory.")
run_path("prep_p.py")
run_path("prep12c.py")
run_path("fresh12set.py")
if "--history" in sys.argv:
    run_path("prep43.py")
    run_path("newset43.py")
