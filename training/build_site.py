"""Assemble the public website: the same pages, with the analysis running in the visitor's browser.

    npm pack onnxruntime-web@1.31.1        (or npm install it anywhere)
    python training/build_site.py path/to/onnxruntime-web site

The result is a folder of plain files. The live copy is on the gh-pages branch.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from export_browser import export  # noqa: E402

HEADERS = """/*
  Cross-Origin-Opener-Policy: same-origin
  Cross-Origin-Embedder-Policy: require-corp
  Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval' blob:; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self' blob:; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'
  X-Content-Type-Options: nosniff
  Referrer-Policy: strict-origin-when-cross-origin
/fonts/*
  Cache-Control: public, max-age=31536000, immutable
"""
URL = "https://adityagabale12.github.io/urban-traffic-anomaly/"  # used only for link previews
ABOUT = "Analyse a traffic video from a fixed camera and find wrong-side driving, stopped vehicles, speeding and near misses. Runs in your browser. The video never leaves your device."
META = f"""<meta name="description" content="{ABOUT}">
<meta property="og:type" content="website">
<meta property="og:title" content="Traffic Anomaly Lab: incident detection from a roadside camera">
<meta property="og:description" content="{ABOUT}">
<meta property="og:url" content="{URL}">
<meta property="og:image" content="{URL}share.png">
<meta name="twitter:card" content="summary_large_image">
<link rel="canonical" href="{URL}">"""


def build(ort: Path, out: Path):
    dist = ort / "dist" if (ort / "dist").exists() else ort
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(ROOT / "web", out)
    page = (out / "index.html").read_text(encoding="utf-8")
    old = next(line for line in page.splitlines() if line.startswith('<meta name="description"'))
    page = page.replace('<html lang="en">', '<html lang="en" data-site>').replace(old, META).replace("<title>Traffic Anomaly Lab</title>", "<title>Traffic Anomaly Lab: incident detection from a roadside camera</title>")
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "_headers").write_text(HEADERS, encoding="utf-8")

    vendor, models = out / "engine" / "vendor", out / "engine" / "models"
    vendor.mkdir()
    for name in ("ort.wasm.min.mjs", "ort.webgpu.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.asyncify.mjs"):
        text = (dist / name).read_text(encoding="utf-8")
        (vendor / name).write_text("\n".join(x for x in text.splitlines() if not x.startswith("//# sourceMappingURL")) + "\n", encoding="utf-8")
    if (ort / "LICENSE").exists():
        shutil.copy(ort / "LICENSE", vendor / "LICENSE")
    export(models)
    big = {"runtime.bin": dist / "ort-wasm-simd-threaded.wasm", "runtime-gpu.bin": dist / "ort-wasm-simd-threaded.asyncify.wasm",
           "yolov8n.bin": ROOT / "models" / "yolov8n.onnx", "sequence.bin": ROOT / "models" / "sequence.onnx", "trees.bin": models / "trees.bin"}  # fmt: skip
    for name, src in big.items():
        (models / name).write_bytes(gzip.compress(src.read_bytes(), 9, mtime=0))
    (models / "sizes.json").write_text(json.dumps({p.name: p.stat().st_size for p in models.iterdir()}), encoding="utf-8")
    print(f"{out}: {sum(p.stat().st_size for p in out.rglob('*') if p.is_file()) / 1e6:.1f} MB, {sum(p.is_file() for p in out.rglob('*'))} files")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
