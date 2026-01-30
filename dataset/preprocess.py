import re
import csv
from pathlib import Path

# Regex to extract PatientID and SliceID from filenames
# Expected format: "000003_01_01_016.png.npz" -> Patient: 000003, Slice: 016
FILENAME_RE = re.compile(r'^(\d+)_.*_(\d+)\.png\.npz$', flags=re.IGNORECASE)

def parse_filename(filepath):
    """Parses PatientID and SliceID from the filename."""
    fname = filepath.name
    match = FILENAME_RE.search(fname)
    if match:
        patient_id = match.group(1)
        slice_id = match.group(2)
        return patient_id, slice_id
    else:
        # Fallback
        return "UNKNOWN", "0"

def create_sorted_csv(folder_path, output_csv_path, phase_name):
    """
    Scans a folder for .npz files, sorts them by Patient->Slice, and saves a CSV.
    """
    print(f"🔍 Scanning {phase_name}: {folder_path}")

    folder_path = Path(folder_path)
    if not folder_path.exists():
        print(f"⚠️  WARNING: Folder not found -> {folder_path}")
        return []

    # 1. Find all .npz files recursively
    files = sorted(list(folder_path.rglob('*.npz')))

    if len(files) == 0:
        print(f"⚠️  WARNING: No .npz files found in {folder_path}!")
        return []

    # 2. Extract Metadata
    meta_list = []
    for f in files:
        pid, sid = parse_filename(f)
        meta_list.append({
            'filepath': str(f),
            'patient_id': pid,
            'slice_id': int(sid) # Convert to int for correct sorting
        })

    # 3. Sort (Crucial for sequential processing if needed later)
    # Sort by Patient ID first, then Slice ID
    meta_list.sort(key=lambda x: (x['patient_id'], x['slice_id']))

    # 4. Save to CSV
    output_csv_path = Path(output_csv_path)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['patient_id', 'slice_id', 'filepath'])
        writer.writeheader()
        for item in meta_list:
            writer.writerow(item)

    print(f"✅ {phase_name}: {len(meta_list)} files sorted and saved.")
    print(f"   📄 Output: {output_csv_path}")
    return meta_list
