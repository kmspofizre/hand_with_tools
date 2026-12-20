"""Integrity and copy counts for the three one-dock reprint orders."""
import csv
import hashlib
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
A = Counter({7: 2, 39: 1, 63: 1, 65: 3})
ADD = Counter({8: 1, 9: 1, 10: 1, 19: 1, 67: 1})


class OneDockPrintTest(unittest.TestCase):
    def test_orders(self):
        manifest = ROOT / "assets/print_E/MANIFEST.csv"
        with manifest.open(encoding="utf-8-sig", newline="") as src:
            hashes = {int(r["№"]): r["SHA-256"] for r in csv.DictReader(src, delimiter=";")}

        def read_order(tag, counts):
            path = ROOT / "print/one-dock" / f"SO101-E-{tag}.zip"
            with ZipFile(path) as archive:
                self.assertIsNone(archive.testzip(), tag)
                names = archive.namelist()
                self.assertEqual(len(names), len(set(names)), tag)
                self.assertTrue(archive.read("00_PRINT_RU.txt").strip(), tag)
                bom = archive.read("01_BOM.csv").decode("utf-8-sig").splitlines()
                rows = list(csv.DictReader(bom, delimiter=";"))
                parts = {p: archive.read(p) for p in names if p.lower().endswith(".stl")}
            self.assertCountEqual([row["Файл"] for row in rows], parts.keys(), tag)
            self.assertEqual(Counter(int(r["№"]) for r in rows), counts, tag)
            for row in rows:
                name, number = row["Файл"], int(row["№"])
                self.assertEqual(int(Path(name).name.split("_")[0]), number, name)
                self.assertEqual(row["Печатать, шт."], "1", name)
                self.assertEqual(row["SHA-256"], hashes[number], name)
                self.assertEqual(hashlib.sha256(parts[name]).hexdigest(), hashes[number], name)
            return parts

        base = read_order("A-MIN-7", A)
        extra = read_order("ADD-5-FR1", ADD)
        full = read_order("B-MIN-12", A + ADD)
        self.assertTrue(base.keys().isdisjoint(extra))
        self.assertEqual(full.keys(), base.keys() | extra.keys())
        for name, data in {**base, **extra}.items():
            self.assertTrue(full[name] == data, name)


if __name__ == "__main__":
    unittest.main()
