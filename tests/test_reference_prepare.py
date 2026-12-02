"""The reference builder retains the exact certified pixels across readers."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile

from PIL import Image

from scripts.prepare_vifb_reference import digest, prepare


class ReferencePreparationTests(unittest.TestCase):
    def test_lossless_reference_keeps_label_filename(self):
        encoded = io.BytesIO()
        sample = Image.new("RGB", (12, 8))
        sample.putdata([((x * 7) % 256, (x * 13) % 256, (x * 3) % 256) for x in range(96)])
        sample.save(encoded, format="JPEG")
        raw = encoded.getvalue()
        with Image.open(io.BytesIO(raw)) as im:
            expected = im.convert("RGB").tobytes()
        entry = dict(path="IR/scene.jpg", member="raw/scene.jpg", width=12, height=8,
                     sha256=digest(raw), rgb_sha256=digest(expected))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "source.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr(entry["member"], raw)
            prepare(archive, root / "images", dict(archive_sha256=digest(archive.read_bytes()), files=[entry]))
            with Image.open(root / "images" / entry["path"]) as out:
                self.assertEqual(out.format, "PNG")
                self.assertEqual(out.convert("RGB").tobytes(), expected)


if __name__ == "__main__":
    unittest.main()
