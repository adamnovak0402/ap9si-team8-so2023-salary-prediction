# Unzips the Stack Overflow Developer Survey 2023 from the zip in Data/ and checks the checksum of the csv.
# The zip is part of the repository, it is downloaded only if somebody deleted it.

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import PurePosixPath

from config import DATA_CSV_SHA256, DATA_DIR, DATA_FILES, DATA_URL, DATA_ZIP, RAW_CSV

CHUNK_BYTES = 1 << 20
TIMEOUT_SECONDS = 120


# Compute the SHA-256 of a file, reading it in chunks.
def sha256OfFile(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        chunk = file.read(CHUNK_BYTES)
        while chunk:
            digest.update(chunk)
            chunk = file.read(CHUNK_BYTES)
    return digest.hexdigest()


# Download a file from an https address.
def fetchFile(url, target):
    if not url.startswith("https://"):
        raise ValueError(f"Refusing to download from a non-https URL: {url}")
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response, open(target, "wb") as out:
        shutil.copyfileobj(response, out, CHUNK_BYTES)


# Extract only the files we want by their name, we ignore the folders stored in the zip.
def extractFiles(archive, destination, names):
    written = []
    with zipfile.ZipFile(archive) as zf:
        byName = {}
        for info in zf.infolist():
            if not info.is_dir():
                byName[PurePosixPath(info.filename).name] = info
        missing = [name for name in names if name not in byName]
        if missing:
            raise FileNotFoundError(f"The archive does not contain: {', '.join(missing)}")
        for name in names:
            target = destination / name
            with zf.open(byName[name]) as source, open(target, "wb") as out:
                shutil.copyfileobj(source, out, CHUNK_BYTES)
            written.append(target)
    return written


# Unzip the survey files into Data/ and check that the csv is the official one.
def unzipData(force=False):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    wanted = [name for name in DATA_FILES if force or not (DATA_DIR / name).exists()]
    if not wanted:
        print(f"All data files are already in {DATA_DIR} (use force=True to unzip again).")
        return

    if not DATA_ZIP.exists():
        print(f"{DATA_ZIP.name} is missing, downloading {DATA_URL}")
        partFile = DATA_ZIP.with_suffix(".part")
        fetchFile(DATA_URL, partFile)
        partFile.replace(DATA_ZIP)

    for path in extractFiles(DATA_ZIP, DATA_DIR, wanted):
        print(f"Wrote {path}")

    digest = sha256OfFile(RAW_CSV)
    if digest != DATA_CSV_SHA256:
        raise RuntimeError(f"{RAW_CSV.name} has SHA-256 {digest}, expected {DATA_CSV_SHA256}")
    print(f"Checksum of {RAW_CSV.name} verified.")


if __name__ == "__main__":
    unzipData()
