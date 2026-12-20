from remotezip import RemoteZip
from pathlib import PurePosixPath

url = "https://zenodo.org/records/10991581/files/Trial001_1.zip?download=1"

with RemoteZip(url) as z:
    files = [n for n in z.namelist() if not n.endswith("/")]
    folders = sorted({str(PurePosixPath(f).parent) for f in files})

    print(f"Total files: {len(files)}")
    print(f"\nUnique folders ({len(folders)} total, showing first 25):")
    for folder in folders[:25]:
        print(" ", folder)

    print("\nSample filenames across the archive:")
    step = max(1, len(files) // 12)
    for f in files[::step][:12]:
        print(" ", f)