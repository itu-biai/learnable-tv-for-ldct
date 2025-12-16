import re
import json
import random
import csv
from pathlib import Path
from collections import Counter
import numpy as np

FILENAME_RE = re.compile(r"^(\d+)_.*_(\d+)\.png\.npz$", flags=re.IGNORECASE)


def extract_patient_id(p):
    m = FILENAME_RE.search(p.name)
    return m.group(1) if m else "UNKNOWN"


def extract_slice_id(p):
    m = FILENAME_RE.search(p.name)
    return m.group(2) if m else "UNKNOWN"


def _numeric(s):
    try:
        return int(s)
    except:
        return -1


def create_split_list(directory, out_path_prefix, sample_stat_n=0):
    directory = Path(directory)
    if not directory.exists():
        return []

    file_paths = sorted(list(directory.rglob("*.npz")))
    if not file_paths:
        return []

    rows = []
    dup_check = set()
    per_patient = Counter()

    for fp in file_paths:
        pid = extract_patient_id(fp)
        sid = extract_slice_id(fp)
        key = (pid, sid)
        dup_check.add(key)
        per_patient[pid] += 1
        rows.append(
            {
                "patient": pid,
                "slice_id": sid,
                "filepath": str(fp),
            }
        )

    rows.sort(key=lambda r: (_numeric(r["patient"]), _numeric(r["slice_id"])))

    out_root = Path(out_path_prefix).parent
    out_root.mkdir(parents=True, exist_ok=True)

    csv_path = Path(str(out_path_prefix) + ".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient", "slice_id", "filepath"])
        writer.writeheader()
        writer.writerows(rows)

    json_path = Path(str(out_path_prefix) + ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    return rows
