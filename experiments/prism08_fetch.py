"""Reproduce the exact external inputs. Keep original corpora out of git."""
from hashlib import sha256
from pathlib import Path
import subprocess
from experiments.prism08_data import ROOT, SCONE

FILES = {
    "train.json":"dabf923a1c5390e2a0e5ea5a869cd687bad0ccb10a0e4bd12739c3c47a678976",
    "dev.json":"a711d8c8e3f6654ced775d8e91815d665ac414ae25c34a4ebedc853ec0a8d4f6",
    "test.json":"376d894b925316248c4dc164be56489830cacfb4c4483b0f62ac4731b488d693",
    "p2.bin":"be441584a6829d2c719bc12024d2fbbb0d9bdeee103758f7343f143a38c4b4a4",
    "p2test.bin":"65b4565b7621984c6dc0913f0471757354b1a3e7d760eaf8b8141e52f0e013b6",
}
RANGES = {"p2.bin":"122493462-210781564","p2test.bin":"3826334-4495555"}
DRIVE = "https://drive.usercontent.google.com/download?id=1foVr1MPqPqBQgoOqVgVFWUIwXERPMM4I&export=download&confirm=t"


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    for name,digest in FILES.items():
        path = ROOT/name
        if not path.exists():
            if name in RANGES:
                args = ["-r",RANGES[name],DRIVE]
            else:
                args = [f"https://raw.githubusercontent.com/lil-lab/scone/{SCONE}/data/alchemy/{path.stem}_sequences.json"]
            temp = path.with_suffix(".partial")
            subprocess.run(["curl","-fsSL","--max-filesize","90000000",*args,"-o",str(temp)],check=True)
            if sha256(temp.read_bytes()).hexdigest()!=digest:
                raise ValueError(f"Unexpected download for {name}. Check source revision.")
            temp.replace(path)
        if sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f"Checksum mismatch: {path}")
        print("verified",name)


if __name__=="__main__":
    main()
