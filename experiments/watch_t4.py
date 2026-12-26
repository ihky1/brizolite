"""Monitor a submitted T4 pilot without creating additional versions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("kernel")
    parser.add_argument("version",type=int)
    args = parser.parse_args()
    target = f"{args.kernel}/{args.version}"
    dest = Path("runs/pilot")/f"t4-v{args.version}"
    dest.mkdir(exist_ok=True,parents=True)
    for _ in range(360):
        try:
            status = subprocess.check_output(
                ["kaggle","kernels","status",args.kernel], text=True, timeout=30)
            print(datetime.now().isoformat(),status.strip(),flush=True)
            if ".COMPLETE" in status:
                subprocess.run(["kaggle","kernels","output",target,"-p",str(dest),
                                "--file-pattern",r"^(joint-17\.safetensors|pilot\.json)$",
                                "--force"],check=True,timeout=120)
                stats = json.loads((dest/"pilot.json").read_text())
                if "T4" not in stats["device"]:
                    raise ValueError(stats["device"])
                from experiments.import_pilot51 import main as load_weights
                load_weights(dest.name)
                return
            if any(state in status for state in (".ERROR",".CANCEL",".FAIL")):
                subprocess.run(["kaggle","kernels","logs",args.kernel])
                raise SystemExit(1)
        except subprocess.SubprocessError as err:
            print(err,flush=True)
        time.sleep(40)
    raise SystemExit("Local monitor timed out")


if __name__=="__main__":
    main()
