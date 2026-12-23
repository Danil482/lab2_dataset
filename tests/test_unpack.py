import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import py7zr
from unpack import extract, verify


class ArchiveTest(unittest.TestCase):
    def test_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with py7zr.SevenZipFile(root / "test.7z", "w", password="fixture",
                                    header_encryption=True) as archive:
                archive.writestr(b"pair,score\n", "pairs.csv")
            data = (root / "test.7z").read_bytes()
            n = len(data) // 3
            expected = []
            for i, piece in enumerate([data[:n], data[n:2*n], data[2*n:]], 1):
                path = root / f"lab2_core.7z.{i:03}"
                path.write_bytes(piece)
                expected.append((len(piece), hashlib.sha256(piece).hexdigest()))
            with patch("unpack.VOLUMES", expected):
                verify(root)
                extract(root, root / "out", "fixture")
                self.assertEqual((root / "out/pairs.csv").read_bytes(), b"pair,score\n")
                path.write_bytes(bytes(len(piece)))
                with self.assertRaises(SystemExit):
                    verify(root)
