import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import dataset_setup_v3 as setup


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "data"
        self.sibling = self.root / "data_backup"
        self.sibling.mkdir()

    def extract(self, kind, name, entry_type=tarfile.REGTYPE):
        if kind == "zip":
            archive = self.root / "example.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr(name, b"sample")
            setup.safe_extract_zip(archive, self.dest)
            return

        archive = self.root / "example.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            member = tarfile.TarInfo(name)
            member.type = entry_type
            if member.isfile():
                member.size = len(b"sample")
            tar.addfile(member, io.BytesIO(b"sample"))
        if kind == "tar":
            setup.safe_extract_tar(archive, self.dest)
            return

        data = archive.read_bytes()
        parts = [self.root / "part-0", self.root / "part-1"]
        parts[0].write_bytes(data[:len(data) // 2])
        parts[1].write_bytes(data[len(data) // 2:])
        setup._extract_video_parts(parts, self.dest)

    def test_nested_files(self):
        for kind in ("tar", "split", "zip"):
            with self.subTest(kind=kind):
                self.extract(kind, f"./folder/{kind}")
                self.assertEqual((self.dest / "folder" / kind).read_bytes(), b"sample")

    def test_directory_boundaries(self):
        self.dest.mkdir()
        (self.dest / "link").symlink_to(self.sibling, target_is_directory=True)
        for kind in ("tar", "split", "zip"):
            for name in ("../data_backup/file", str(self.sibling / "file"), "link/file"):
                with self.subTest(kind=kind, name=name):
                    with self.assertRaises(RuntimeError):
                        self.extract(kind, name)
                    self.assertEqual(list(self.sibling.iterdir()), [])

    def test_tar_rejects_links_and_special_files(self):
        for kind in ("tar", "split"):
            for entry_type in (tarfile.SYMTYPE, tarfile.LNKTYPE, tarfile.FIFOTYPE):
                with self.subTest(kind=kind, entry_type=entry_type):
                    with self.assertRaises(RuntimeError):
                        self.extract(kind, "entry", entry_type)

    def test_audio_validates_before_cleanup(self):
        raw = self.root / "audio_tasks"
        raw.mkdir()
        with tarfile.open(raw / "example.tar", "w") as tar:
            tar.addfile(tarfile.TarInfo("../other/file"))
        with patch.object(setup, "_remove_path") as remove:
            with self.assertRaises(RuntimeError):
                setup.prepare_audio_tasks(self.root)
            remove.assert_not_called()


if __name__ == "__main__":
    unittest.main()
