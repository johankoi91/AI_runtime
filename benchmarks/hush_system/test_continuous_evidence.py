"""Verify that independent edits to a measured PRD trace are rejected."""
import argparse
from pathlib import Path

if __package__:
    from .verify_continuous import read, verify
else:
    from verify_continuous import read, verify


def check_changes(path):
    trial = read(path)  # The unmodified archive must first pass every check.
    first = trial["lanes"][0]
    frame = first["trace"][0]
    outcome = trial["trace_columns"].index("outcome")
    fault = next(s for s in trial["stages"] if s["name"] == "fault")
    cases = [
        ("CPU", trial, "user_ms", trial["user_ms"] + 10),
        ("delivery", frame, outcome, "fallback" if frame[outcome] == "enhanced" else "enhanced"),
        ("latency", first, "ready_p99_ms", first["ready_p99_ms"] + 1),
        ("fault", fault, "fault_injected", not fault["fault_injected"]),
        ("batch", first["first_step"], "batch_id", first["trace"][0][trial["trace_columns"].index("batch_id")]),
    ]
    for name, container, key, changed in cases:
        original = container[key]
        container[key] = changed
        try:
            verify(trial)
        except ValueError as exc:
            print(f"Rejected {name} edit ({exc})")
        else:
            raise AssertionError(f"Accepted falsified {name} evidence")
        finally:
            container[key] = original
    verify(trial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    check_changes(parser.parse_args().archive)
