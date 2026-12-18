"""Create a single private, offline Hush browser demo from the validated local model."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import wave

HERE = Path(__file__).resolve().parent

def b64(data):
    return base64.b64encode(data).decode("ascii")

def source(name):
    path = HERE / "resources" / ("hush-demo-" + name + ".wav")
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getsampwidth(), f.getnchannels()) != (16000, 2, 1):
            raise ValueError("expected 16 kHz PCM16 mono")
        return b64(f.readframes(f.getnframes()))

def build(directory):
    data = (directory / "graph.bin").read_bytes()
    index = json.loads((directory / "graph.json").read_text())
    if not index or any(n <= 0 or at < 0 or (at + n)*4 > len(data) for at, n in index.values()):
        raise ValueError("invalid weights")
    runtime = "\n".join((HERE / ("monitor_" + part + ".js")).read_text()
                        for part in ("graph", "dsp", "worker"))
    bundle = dict(index=index, weights=b64(data), a=source("target"), b=source("background"),
                  source=runtime, weights_sha256=hashlib.sha256(data).hexdigest())
    script = (HERE / "monitor_playback.js").read_text().replace(
        "__BUNDLE__", json.dumps(bundle, separators=(",", ":")).replace("<", "\\u003c"))
    notice = "\n".join((HERE / "resources" / name).read_text(encoding="utf-8")
                       for name in ("THIRD_PARTY_NOTICES.md", "HUSH-LICENSE.txt"))
    html = (HERE / "monitor_browser.html").read_text().replace("__ENGINE__", script)
    return html.replace("</body>", "<!--\n" + notice.replace("--", "—") + "\n-->\n</body>")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(build(args.export),encoding="utf-8")
