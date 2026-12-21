"""Rebuild the Ray download and refresh its URL whenever an asset changes."""
from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
assets = ["ray/logo.svg", "ray/mark.svg", "ray/preview.svg", "stone.png", "stone-dark.png"]


def build():
    page = root / "index.html"
    html = page.read_text()
    old = re.search(r'class="kit" href="([\w.-]+\.zip)"', html)[1]
    files = {Path(p).name: (root / p).read_bytes() for p in assets}
    version = sha256(b"".join(files.values())).hexdigest()[:10]
    name = f"brizolite-ray-{version}.zip"
    with ZipFile(root / name, "w", ZIP_DEFLATED) as kit:
        for filename, data in files.items():
            kit.writestr(filename, data)
    with ZipFile(root / name) as kit:
        assert {k: kit.read(k) for k in kit.namelist()} == files
    page.write_text(html.replace(old, name))
    print(name)


if __name__ == "__main__":
    build()
