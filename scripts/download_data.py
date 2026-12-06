"""Download raw data. Usage: python scripts/download_data.py [--force]

--force re-downloads everything (use it daily for the current season, which keeps growing).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cbb import data  # noqa: E402

CURRENT_SEASON = 2027  # 2026-27

if __name__ == "__main__":
    force = "--force" in sys.argv
    data.download(range(2010, CURRENT_SEASON), force=force)
    data.download([CURRENT_SEASON], force=True)   # always refresh the live season
    print("done")
