import re
import unittest
from zipfile import ZipFile

from brand.build_kit import assets, root


class BrandKitTests(unittest.TestCase):
    def test_download_matches_current_assets(self):
        html = (root / "index.html").read_text()
        link = re.search(r'class="kit" href="([^"]+)" download', html)[1]
        with ZipFile(root / link) as kit:
            self.assertCountEqual(kit.namelist(), [p.split("/")[-1] for p in assets])
            for path in assets:
                if not path.endswith("preview.svg"):
                    self.assertIn(f'href="{path}" download', html)
                self.assertEqual(kit.read(path.split("/")[-1]), (root / path).read_bytes(),
                                 "Run python3 brand/build_kit.py")
