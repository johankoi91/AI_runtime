"""Make a private, offline listening session with no prerecorded answers."""

import argparse
import base64
import io
import json
from pathlib import Path
import wave

import numpy as np

from quality import HERE, LEVELS, TRACKS, check, mix, read, renderer, rms, sha


def audio(x, level):
    pcm = np.round(x * level / rms(x) * 32767)
    check(np.max(np.abs(pcm)) < 32767, "clipping")
    sink = io.BytesIO()
    with wave.open(sink, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        out.writeframes(pcm.astype("<i2").tobytes())
    return "data:audio/wav;base64," + base64.b64encode(sink.getvalue()).decode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "bundle", "corpus", "result", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    results = json.loads(args.result.read_text())
    references = json.loads((HERE / "references.json").read_text())
    corpus = json.loads(args.corpus.read_text())
    ids = list(references)
    inputs = {k: read(args.root, k, corpus[k]) for k in ids}
    run = renderer(args.root, args.bundle)
    tests = []
    for i, target in enumerate(ids):
        for j, db in enumerate(LEVELS):
            # One fixed background per target. Both matching tests reuse the same excerpt.
            masker = ids[(i + 1) % len(ids)]
            case, = [row for row in results["cases"] if row["target"] == target
                     and row["background"] == masker and row["background_db"] == db]
            tracks = run(mix(inputs[target], inputs[masker], db))
            for name in TRACKS:
                check(case[name]["pcm_sha256"] == sha(tracks[name].tobytes()),
                      "ASR and listening-test PCM mismatch")
            tracks["clean"] = inputs[target]
            begin = 16000 * (1 + 4 * j)
            excerpts = {k: x[begin:begin + 64000] for k, x in tracks.items()}
            check(all(len(x) == 64000 and rms(x) > 1e-5 for x in excerpts.values()), "short excerpt")
            level = min(.06, *(rms(x) * .94 / float(np.max(np.abs(x))) for x in excerpts.values()))
            clips = {k: audio(x, level) for k, x in excerpts.items()}
            tests.append(dict(target=target, background=masker, background_db=db, offset=begin,
                              rms=float(level), clips=clips))
    data = dict(records=tests, source=sha(args.result.read_bytes()))
    html = (HERE / "blind.html").read_text().replace("__TRIALS__", json.dumps(data))
    with args.output.open("x") as f:
        f.write(html)
    print("9 excerpts matched against the measured signals. 18 listener decisions pending.")


if __name__ == "__main__":
    main()
