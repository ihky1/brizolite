"""Verify pilot outputs before registering them with Inspector."""
import argparse
import shutil
from safetensors.torch import load_file
from experiments.import_pilot51 import PILOT, DEST, NAME, verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local",action="store_true")
    args = parser.parse_args()
    reference = load_file(DEST/"both"/NAME)
    reports = {}
    for key in (("cpu","mps") if args.local else ("cpu","mps","modal")):
        row = verify(PILOT/key, reference)
        if key == "modal":
            if not any(gpu in row["device"] for gpu in ("L4","A10","T4")):
                raise ValueError(row["device"])
        elif row["device"] != key:
            raise ValueError(row["device"])
        if reports:
            for field in ("parameters","rows_sha256","seed","steps","transformers"):
                if reports["cpu"][field] != row[field]:
                    raise ValueError(field)
        reports[key] = row
        total = sum(row[field] for field in ("corpus_s","prepare_s","fit_with_validation_s"))
        print(key, total, row["fit_with_validation_s"],
              [row["validation"][-1][s]["accuracy"] for s in ("dev","criteria")])
    for key in reports:
        dest = DEST/key
        dest.mkdir(exist_ok=True)
        for file in ("pilot.json",NAME):
            tmp = dest/(file+".part")
            shutil.copyfile(PILOT/key/file,tmp)
            tmp.replace(dest/file)
    if not args.local:
        shutil.copyfile(PILOT/"modal/elapsed.txt",DEST/"modal/elapsed.txt")


if __name__=="__main__":
    main()
