"""Independent, local Whisper WER and waveform fidelity checks for Hush."""

import argparse
import ctypes as ct
import hashlib
import importlib.metadata as packages
import itertools
import json
import math
from pathlib import Path
import platform
import re
import statistics
import subprocess

import numpy as np
import scipy.signal
import soundfile
import torch
import whisper

HERE = Path(__file__).resolve().parent
BUNDLE_SHA256 = "45632ccaa82b71bb743d6caa7c78e983fe2f2790a3af7f6ec48e6ed7ba085df6"
LEVELS = (-18, -6, 0)
TRACKS = ("mix", "hush", "guard")
MODEL = "tiny.en"


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(root, identifier, expected):
    source = root / "audio" / (identifier + ".ogg")
    check(sha(source.read_bytes()) == expected["sha256"], "unexpected source audio")
    samples, rate = soundfile.read(source, dtype="float32")
    check(samples.ndim == 1 and abs(len(samples) / rate - expected["seconds"]) < .02,
          "unexpected audio format")
    out = scipy.signal.resample_poly(samples, 16000, rate).astype("float32")
    check(np.isfinite(out).all() and rms(out) > .001, "missing or invalid audio")
    return out


def rms(samples):
    return np.sqrt(np.mean(np.square(samples, dtype=np.float64)))


def mix(target, other, background_db):
    # Match RMS over the portion actually mixed, including any wrapped samples.
    other = np.resize(other, len(target))
    gain = rms(target) / rms(other) * 10 ** (background_db / 20)
    y = target + other * gain
    scale = min(1., .88 / float(np.max(np.abs(y))))
    return (scale * y).astype("float32")


def renderer(root, archive):
    dll = ct.CDLL(str((root / "render.dylib").resolve()))
    vector = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    dll.render_hush.argtypes = (ct.c_char_p, vector, ct.c_size_t, vector, vector)
    dll.render_hush.restype = ct.c_int
    check(sha(archive.read_bytes()) == BUNDLE_SHA256, "Hush model hash mismatch")

    def run(audio):
        raw, wet = (np.full_like(audio, np.nan) for _ in range(2))
        rc = dll.render_hush(bytes(archive), audio, len(audio), raw, wet)
        check(not rc and np.isfinite(raw).all() and np.isfinite(wet).all(), "invalid Hush render")
        return {"mix": audio, "hush": raw, "guard": wet}
    return run


def words(text):
    # Keep spelling and contractions. Normalize common titles and hyphenation.
    text = text.lower().replace("’", "'").replace("to-day", "today")
    text = re.sub(r"\bmrs\b\.?", "missus", text)
    return re.findall("[a-z0-9]+(?:'[a-z]+)?", text)


def distance(reference, hypothesis):
    """Levenshtein edits. Break equal-cost ties deterministically."""
    a, b = words(reference), words(hypothesis)
    check(bool(a), "empty reference")
    row = [(i, 0, 0, i) for i in range(len(b) + 1)]
    for i, word in enumerate(a, 1):
        prior, row = row, [(i, 0, i, 0)]
        for j, heard in enumerate(b, 1):
            options = []
            for cell, edit in ((prior[j - 1], int(word != heard)), (prior[j], 2), (row[-1], 3)):
                new = list(cell)
                if edit:
                    new[0] += 1
                    new[edit] += 1
                options.append(tuple(new))
            row.append(min(options))
    count, substitutions, deletions, insertions = row[-1]
    return dict(words=len(a), substitutions=substitutions, deletions=deletions,
                insertions=insertions, errors=count, wer_pct=100 * count / len(a))


def score(clean, audio):
    target = clean.astype("float64") - clean.mean(dtype=np.float64)
    y = audio.astype("float64") - audio.mean(dtype=np.float64)
    projection = np.sum(y * target) / np.sum(target * target) * target
    return 20 * math.log10(max(rms(projection), 1e-12) / max(rms(y - projection), 1e-12))


def recognize(model, text, audio):
    result = model.transcribe(audio, language="en", temperature=0, fp16=False,
                              condition_on_previous_text=False, verbose=None)
    heard = result["text"].strip()
    return dict(asr=heard, **distance(text, heard), samples=len(audio), pcm_sha256=sha(audio.tobytes()),
                peak=float(np.max(np.abs(audio))))


def summarize(rows, tracks):
    result = {}
    for name in tracks:
        group = [r[name] for r in rows]
        sums = {k: sum(t[k] for t in group)
                for k in ("words", "errors", "substitutions", "deletions", "insertions")}
        sums["wer_pct"] = 100 * sums["errors"] / sums["words"]
        if "si_sdr_db" in group[0]:
            sums["median_si_sdr_db"] = statistics.median(t["si_sdr_db"] for t in group)
            deltas = [r[name]["errors"] - r["mix"]["errors"] for r in rows]
            sums.update(fewer=sum(d < 0 for d in deltas), same=deltas.count(0),
                        more=sum(d > 0 for d in deltas))
        result[name] = sums
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory with audio/, models/, render.dylib")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("corpus", type=Path, help="benchmarks/hush_quality/corpus.json")
    parser.add_argument("output", type=Path, help="new result directory")
    args = parser.parse_args()
    chip = subprocess.check_output(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    check(chip == "Apple M5 Pro" and platform.machine() == "arm64", "M5 Pro required")
    args.output.mkdir(parents=True, exist_ok=False)
    refs = json.loads((HERE / "references.json").read_text())
    corpus = json.loads(args.corpus.read_text())
    check(set(refs) == set(corpus) and len(refs) == 3, "unexpected corpus")
    inputs = {k: read(args.root, k, corpus[k]) for k in refs}
    run = renderer(args.root, args.bundle)
    checkpoint = args.root / "models" / (MODEL + ".pt")
    digest = sha(checkpoint.read_bytes())
    check(digest == whisper._MODELS[MODEL].split("/")[-2], "ASR checkpoint mismatch")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    model = whisper.load_model(str(checkpoint), device="cpu")
    report = dict(chip=chip, os=platform.mac_ver()[0], model=MODEL, asr_sha256=digest,
                  bundle_sha256=BUNDLE_SHA256, refs=refs, method="English, greedy, temperature 0, CPU FP32",
                  packages={p: packages.version(p) for p in
                            ("openai-whisper", "torch", "scipy", "soundfile", "numpy")},
                  input_sha256={k: corpus[k]["sha256"] for k in refs},
                  files_sha256={p.name: sha(p.read_bytes()) for p in
                                (HERE / "quality.py", HERE / "render.cpp", HERE / "references.json",
                                 args.root / "render.dylib")}, clean=[], cases=[])
    for key, audio in inputs.items():
        report["clean"].append(dict(target=key, clean=recognize(model, refs[key]["text"], audio)))
        print(key, report["clean"][-1]["clean"]["asr"], flush=True)
    for db in LEVELS:
        for a, b in itertools.permutations(inputs, 2):
            tracks = run(mix(inputs[a], inputs[b], db))
            row = dict(target=a, background=b, background_db=db)
            for name, y in tracks.items():
                row[name] = dict(**recognize(model, refs[a]["text"], y), si_sdr_db=score(inputs[a], y))
            report["cases"].append(row)
            print(db, a, b, [row[k]["errors"] for k in TRACKS], flush=True)
    summary = {"clean": summarize(report["clean"], ["clean"])["clean"]}
    for db in LEVELS:
        selected = [r for r in report["cases"] if r["background_db"] == db]
        summary[str(db)] = summarize(selected, TRACKS)
    report["summary"] = summary
    (args.output / "quality.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
