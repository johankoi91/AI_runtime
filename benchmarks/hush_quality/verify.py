"""Check evidence with the Python standard library. No recognizer or audio required."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics


def check(test, msg):
    if not test:
        raise ValueError(msg)


def tokenize(text):
    norm = re.sub(r"\bmrs\b\.?", "missus", text.lower().replace("’", "'").replace("to-day", "today"))
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", norm)


def edits(a, b):
    # Each cell stores (total, substitutions, deletions, insertions). Use the
    # lexicographically smallest tuple among optimal alignments.
    matrix = {(0, j): (j, 0, 0, j) for j in range(len(b) + 1)}
    for i in range(1, len(a) + 1):
        matrix[i, 0] = i, 0, i, 0
        for j in range(1, len(b) + 1):
            cost = int(a[i - 1] != b[j - 1])
            q, s, d, f = matrix[i - 1, j - 1]
            u, v, w, t = matrix[i - 1, j]
            e, h, k, m = matrix[i, j - 1]
            matrix[i, j] = min((q + cost, s + cost, d, f), (u + 1, v, w + 1, t), (e + 1, h, k, m + 1))
    return matrix[len(a), len(b)]


def verify(data, corpus):
    here = Path(__file__).resolve().parent
    refs = json.loads((here / "references.json").read_text())
    files = data["files_sha256"]
    for name in ("references.json", "render.cpp", "quality.py"):
        check(hashlib.sha256((here / name).read_bytes()).hexdigest() == files[name], name + " changed")
    check(data["refs"] == refs and data["chip"] == "Apple M5 Pro", "source or hardware changed")
    check(data["bundle_sha256"] == "45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6" and
          data["model"] == "tiny.en" and
          data["asr_sha256"] == "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03",
          "model changed")
    check(data["input_sha256"] == {k: v["sha256"] for k, v in corpus.items()}, "source audio changed")
    check(len(data["clean"]) == 3 and {r["target"] for r in data["clean"]} == set(refs), "clean set")
    pairs = set(itertools.permutations(refs, 2))
    check(len(data["cases"]) == 18, "expected 18 mixtures")
    stages = ("mix", "hush", "guard")
    columns = ("errors", "substitutions", "deletions", "insertions")
    for level in ("clean", -18, -6, 0):
        clean = level == "clean"
        rows = data["clean"] if clean else [r for r in data["cases"] if r["background_db"] == level]
        if not clean:
            check({(r["target"], r["background"]) for r in rows} == pairs, "missing ordered pair")
        for stage in (("clean",) if clean else stages):
            totals = data["summary"]["clean"] if clean else data["summary"][str(level)][stage]
            for row in rows:
                track = row[stage]
                reference = tokenize(refs[row["target"]]["text"])
                check(len(reference) == track["words"] and
                      edits(reference, tokenize(track["asr"])) == tuple(track[k] for k in columns),
                      "wrong edit counts")
                check(re.fullmatch("[0-9a-f]{64}", track["pcm_sha256"]) and
                      0 < track["peak"] < float("inf") and
                      abs(track["samples"] - corpus[row["target"]]["seconds"] * 16000) <= 2,
                      "invalid audio metadata")
                check(math.isclose(track["wer_pct"], 100 * track["errors"] / len(reference)), "track WER")
            check(all(totals[k] == sum(r[stage][k] for r in rows) for k in columns + ("words",)) and
                  math.isclose(totals["wer_pct"], 100 * totals["errors"] / totals["words"]), "pooled WER")
            if not clean:
                values = [r[stage]["si_sdr_db"] for r in rows]
                check(all(map(math.isfinite, values)) and
                      math.isclose(totals["median_si_sdr_db"], statistics.median(values)), "SI-SDR summary")
                delta = [r[stage]["errors"] - r["mix"]["errors"] for r in rows]
                check([totals[k] for k in ("fewer", "same", "more")] ==
                      [sum(v < 0 for v in delta), delta.count(0), sum(v > 0 for v in delta)], "paired WER")
    print("Verified 3 clean and 54 mixed-condition transcripts, edit counts and SI-SDR summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()
    verify(json.loads(args.result.read_text()), json.loads(args.corpus.read_text()))
