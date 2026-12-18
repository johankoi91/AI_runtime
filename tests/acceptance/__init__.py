"""Checks for a supplied capture directory. Run via tests/run_acceptance.py."""
import json
from pathlib import Path
import sys
import unittest

import verify_realtime

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "apps"))
REPORTS = ROOT / "docs/heterogeneous"


class CaptureCase(unittest.TestCase):
    def __init__(self, method, directory, check_pages):
        super().__init__(method)
        self.directory = directory
        self.gaps = directory / "gaps"
        self.check_pages = check_pages

    def path(self, name):
        """Allow uncompressed captures straight from the native runners."""
        path = self.directory / name
        if path.suffix == ".gz" and not path.exists():
            plain = path.with_suffix("")
            if plain.is_file():
                return plain
        return path

    def read(self, name):
        with verify_realtime.read(self.path(name)) as source:
            return json.load(source)

    def capture(self, name):
        return self.read(f"gaps/{name}.json.gz")

    def compare_page(self, filename, rendered):
        if self.check_pages:
            self.assertEqual((REPORTS / filename).read_text(encoding="utf-8").rstrip(),
                             rendered.rstrip())
