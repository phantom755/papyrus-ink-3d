"""MIT. Load v2 from this checkout without changing its commands or manifests."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent / "runner"
if not (RUNNER / "predictor.py").is_file():
    raise RuntimeError("Use the stream directory alongside the v2 runner.")
if str(RUNNER) not in sys.path:
    sys.path.insert(0, str(RUNNER))
