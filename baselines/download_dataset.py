"""Download and extract Stanford's pretrained GloVe 42B 300d vectors."""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional


GLOVE_FILENAME = "glove.42B.300d.txt"
GLOVE_ARCHIVE_URL = "https://huggingface.co/stanfordnlp/glove/resolve/main/glove.42B.300d.zip"
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
BASELINE_DIR = Path(__file__).resolve().parent


def download_and_extract_glove(destination_dir: Optional[Path] = None) -> Path:
    """Download the archive if needed and leave the extracted TXT in destination_dir."""
    destination_dir = destination_dir or BASELINE_DIR
    destination_dir.mkdir(parents=True, exist_ok=True)
    vector_path = destination_dir / GLOVE_FILENAME
    if vector_path.is_file() and vector_path.stat().st_size > 0:
        print(f"[GloVe] Already available: {vector_path}")
        return vector_path

    archive_path = destination_dir / "glove.42B.300d.zip"
    downloaded_archive = False
    if not archive_path.is_file():
        partial_archive = destination_dir / "glove.42B.300d.zip.part"
        print(f"[GloVe] Downloading {GLOVE_ARCHIVE_URL}")
        try:
            with urllib.request.urlopen(GLOVE_ARCHIVE_URL) as response:
                total_size = int(response.headers.get("Content-Length", "0"))
                downloaded = 0
                last_reported = 0
                with partial_archive.open("wb") as target:
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        target.write(chunk)
                        downloaded += len(chunk)
                        if downloaded - last_reported >= 100 * DOWNLOAD_CHUNK_SIZE:
                            if total_size:
                                print(
                                    f"[GloVe] Downloaded {downloaded / (1024 ** 3):.2f} "
                                    f"/ {total_size / (1024 ** 3):.2f} GiB"
                                )
                            else:
                                print(
                                    f"[GloVe] Downloaded {downloaded / (1024 ** 3):.2f} GiB"
                                )
                            last_reported = downloaded
            os.replace(partial_archive, archive_path)
            downloaded_archive = True
        except Exception:
            if partial_archive.exists():
                partial_archive.unlink()
            raise

    partial_vector = destination_dir / f"{GLOVE_FILENAME}.part"
    print(f"[GloVe] Extracting {GLOVE_FILENAME} to {destination_dir}")
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members = [
                member
                for member in archive.infolist()
                if not member.is_dir()
                and member.filename.rsplit("/", 1)[-1] == GLOVE_FILENAME
            ]
            if not members:
                raise ValueError(f"{GLOVE_FILENAME} was not found in {archive_path}")
            member = members[0]
            if member.file_size == 0:
                raise ValueError(f"{GLOVE_FILENAME} in {archive_path} is empty")
            with archive.open(member) as source, partial_vector.open("wb") as target:
                while True:
                    chunk = source.read(DOWNLOAD_CHUNK_SIZE)
                    if not chunk:
                        break
                    target.write(chunk)
            if partial_vector.stat().st_size != member.file_size:
                raise ValueError(f"Extracted {GLOVE_FILENAME} has an unexpected size")
        os.replace(partial_vector, vector_path)
    except Exception:
        if partial_vector.exists():
            partial_vector.unlink()
        if downloaded_archive and archive_path.exists():
            archive_path.unlink()
        raise

    if downloaded_archive:
        archive_path.unlink()
    print(f"[GloVe] Ready: {vector_path}")
    return vector_path


if __name__ == "__main__":
    download_and_extract_glove()
