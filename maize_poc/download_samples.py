from remotezip import RemoteZip
from pathlib import Path, PurePosixPath

OUT_DIR = Path("samples")
OUT_DIR.mkdir(exist_ok=True)

ARCHIVES = [
    ("Trial001_1", "https://zenodo.org/records/10991581/files/Trial001_1.zip?download=1"),
    ("Trial001_3", "https://zenodo.org/records/10991581/files/Trial001_3.zip?download=1"),
    ("Trial001_5", "https://zenodo.org/records/10991581/files/Trial001_5.zip?download=1"),
]

SAMPLES_PER_ZIP = 5

for label, url in ARCHIVES:
    print(f"\nConnecting to {label}.zip...")
    with RemoteZip(url) as z:
        imgs = sorted(n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
        folders = sorted({PurePosixPath(f).parent.name for f in imgs})
        print(f"  Dates found: {folders} ({len(imgs)} images)")

        # Pick 5 evenly spaced images across the archive
        step = max(1, len(imgs) // SAMPLES_PER_ZIP)
        chosen = imgs[::step][:SAMPLES_PER_ZIP]

        for remote_path in chosen:
            p = PurePosixPath(remote_path)
            local_name = f"{label}_{p.parent.name}_{p.name}"
            local_path = OUT_DIR / local_name
            with z.open(remote_path) as src, open(local_path, "wb") as dst:
                dst.write(src.read())
            print(f"  Saved: {local_name}")

print(f"\nDone! Check the '{OUT_DIR}' folder.")