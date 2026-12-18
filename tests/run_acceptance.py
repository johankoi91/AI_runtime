"""Run selected checks against a Mac mini capture directory, outside daily tests."""
import argparse
from pathlib import Path
import unittest

from acceptance.delivery import DeviceAndDelivery
from acceptance.measurements import Measurements
from acceptance.routes import RouteEvidence


def main():
    cases = {name[5:]: (cls, name)
             for cls in (DeviceAndDelivery, Measurements, RouteEvidence)
             for name in unittest.defaultTestLoader.getTestCaseNames(cls)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Capture root with raw reports and gaps/ inputs")
    parser.add_argument("--only", nargs="+", choices=sorted(cases), metavar="CHECK",
                        help="Run just these checks. Available checks: " + ", ".join(sorted(cases)))
    parser.add_argument("--check-pages", action="store_true",
                        help="Also compare replay outputs with the shipped HTML for the same run")
    args = parser.parse_args()
    root = args.directory.resolve()
    if not root.is_dir():
        parser.error(f"Capture directory does not exist: {root}")
    suite = unittest.TestSuite()
    for key in args.only or cases:
        cls, method = cases[key]
        suite.addTest(cls(method, root, args.check_pages))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
