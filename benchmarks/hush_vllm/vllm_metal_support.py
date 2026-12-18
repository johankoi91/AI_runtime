"""Read official wheel registries, check actual Metal dispatch, and attempt plugin activation.
Run with Python 3.12 in a separate M5 Pro environment containing both installed wheels.
"""
from pathlib import Path
from importlib import metadata
import sys
import hashlib
import json
import os
import platform
import subprocess
import zipfile


def main():
    os.environ.update(VLLM_NO_USAGE_STATS="1", HF_HUB_OFFLINE="1", DO_NOT_TRACK="1")
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if chip != "Apple M5 Pro" or platform.machine() != "arm64":
        raise RuntimeError("expected M5 Pro")
    result = dict(device=chip, os=platform.mac_ver()[0], python=platform.python_version(),
                  packages={}, hush_inference=False, custom_model=False)
    for package in ("vllm", "vllm-metal"):
        info = json.loads(Path("../"+package+"-latest.json").read_text())
        asset, = [v for v in info["assets"] if v["name"].endswith("arm64.whl")
                  and ("cp312" in v["name"] or "abi3" in v["name"])]
        filename = Path(asset["name"])
        digest = "sha256:"+hashlib.sha256(filename.read_bytes()).hexdigest()
        if digest != asset["digest"]:
            raise ValueError("release wheel hash mismatch")
        dist = metadata.distribution(package)
        with zipfile.ZipFile(filename) as z:
            files = [file for file in z.namelist() if file.endswith(".py")]
            hits = [file for file in files if b"hush" in z.read(file).lower()]
            result["packages"][package] = dict(
                version=dist.version, release=asset["browser_download_url"], digest=digest,
                python_files=len(files), hush_mentions=hits,
                platforms={p.name:p.value for p in dist.entry_points if p.group=="vllm.platform_plugins"})
            if package == "vllm":
                reg=z.read("vllm/model_executor/models/registry.py")
                result["registry_sha256"]=hashlib.sha256(reg).hexdigest()
                result["registry_source_hush"]=b"hush" in reg.lower()
    metal = """import mlx.core as mx, json, platform, importlib.metadata as md
with mx.stream(mx.gpu):
    y = mx.ones((8, 8)) @ mx.ones((8, 8))
    mx.eval(y)
    mx.synchronize()
    print(json.dumps(dict(device=mx.device_info()["device_name"], metal=mx.metal.is_available(),
      python=platform.python_version(), mlx=md.version("mlx"), matmul_sum=mx.sum(y).item())))"""
    for exe in [sys.executable, *sys.argv[1:]]:
        proc=subprocess.run([exe,"-B","-c",metal], capture_output=True, text=True)
        if proc.returncode==0:
            result["mlx_probe"]=json.loads(proc.stdout)
            result["mlx_probe"]["separate_environment"]=exe!=sys.executable
            break
    try:
        import vllm_metal
        result["plugin_imported"]=True
        result["registration"]=vllm_metal.register()
        from vllm.platforms import current_platform
        result["current_platform"]=type(current_platform).__qualname__
    except Exception as exc:
        result["activation_error"]=f"{type(exc).__name__} {exc}"
    try:
        from vllm.model_executor.models.registry import ModelRegistry
        arch=sorted(ModelRegistry.get_supported_archs())
        result["registered_architectures"]=len(arch)
        result["registered_hush"]=[v for v in arch if "hush" in v.lower()]
    except Exception as exc:
        result["registry_import_error"]=f"{type(exc).__name__} {exc}"
    Path("support.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__=="__main__":
    main()
