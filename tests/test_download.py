"""Exercise dataset acquisition without network downloads."""

import hashlib
import io
import tarfile

import pytest

from edgebench.data import download


def test_download_dataset_from_fixture(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        content = b"sample"
        info = tarfile.TarInfo("images/cat.jpg")
        info.size = len(content)
        tar.addfile(info, io.BytesIO(content))
    archive = buffer.getvalue()
    checksum = hashlib.md5(archive, usedforsecurity=False).hexdigest()
    monkeypatch.setattr(download, "ARCHIVES", (("images.tar.gz", "images", checksum),))
    monkeypatch.setattr(download, "urlopen", lambda *args, **kwargs: io.BytesIO(archive))

    download.download_dataset(tmp_path)
    assert (tmp_path / "images" / "cat.jpg").read_bytes() == content

    def unexpected_download(*args, **kwargs):
        pytest.fail("Existing data should not be downloaded again")

    monkeypatch.setattr(download, "urlopen", unexpected_download)
    download.download_dataset(tmp_path)


def test_bad_checksum_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "urlopen", lambda *args, **kwargs: io.BytesIO(b"bad"))
    with pytest.raises(ValueError, match="Checksum mismatch"):
        download.fetch_archive("https://example.invalid/data", tmp_path / "bad.tar.gz", "wrong")
