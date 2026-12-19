import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from astrea.initialization import export_cli


if __name__ == "__main__":
    export_cli()
