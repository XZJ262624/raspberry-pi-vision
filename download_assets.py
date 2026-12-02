"""Download version-pinned public models/data; never uploads camera images."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
ZOO_REV = "d4938dfc9d4ec5d098bfa33e98b3f3345a236586"
DATA_REV = "e1ce0ec731a6482d8a708c641c2030d6a6cc1f31"
ZOO = f"https://huggingface.co/opencv/opencv_zoo/resolve/{ZOO_REV}/models/"
DATA = f"https://huggingface.co/datasets/Heliosoph/EMNIST/resolve/{DATA_REV}/"
ASSETS = {
    "models/yunet.onnx": ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "models/expression.onnx": ZOO + "facial_expression_recognition/facial_expression_recognition_mobilefacenet_2022july.onnx",
    "models/LICENSE_yunet.txt": ZOO + "face_detection_yunet/LICENSE",
    "models/LICENSE_expression.txt": "https://www.apache.org/licenses/LICENSE-2.0.txt",
    "models/expression_upstream_README.md": "https://raw.githubusercontent.com/opencv/opencv_zoo/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/facial_expression_recognition/README.md",
    "data/EMNIST_mirror_README.md": DATA + "README.md",
}
for split in ("train", "test"):
    for kind, suffix in (("images", "idx3"), ("labels", "idx1")):
        name = f"emnist-letters-{split}-{kind}-{suffix}-ubyte.gz"
        ASSETS[f"data/{name}"] = DATA + name


def download(item):
    relative, url = item
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_name(path.name + ".part")
        request = urllib.request.Request(url, headers={"User-Agent": "raspberry-pi-vision/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response, temp.open("wb") as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        temp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"Ready: {relative} ({path.stat().st_size} bytes)", flush=True)
    return relative, {"url": url, "sha256": digest, "bytes": path.stat().st_size}


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        manifest = dict(pool.map(download, ASSETS.items()))
    (ROOT / "assets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
