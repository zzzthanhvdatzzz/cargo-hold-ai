"""Static dashboard contracts. Browser and API tests supplement these checks."""
import re
import subprocess
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parent


class DashboardTests(unittest.TestCase):
    def test_dom_contract(self):
        html = (CODE / 'dashboard/index.html').read_text()
        js = (CODE / 'dashboard/app.js').read_text()
        ids = re.findall(r'id="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)), 'Duplicate DOM ids')
        for name in re.findall(r"\$\('#([A-Za-z0-9_-]+)'\)", js):
            self.assertIn(name, ids)
        for tab in ('home', 'guide', 'history', 'reports', 'fleet'):
            self.assertIn(f'id="tab-{tab}"', html)
        for face in ('floor', 'fore', 'aft', 'port', 'starboard'):
            self.assertIn(f'data-face="{face}"', html)
        self.assertIn('type="password"', html)
        self.assertNotRegex(html, r'(?:src|href)=["\']https?://')

    def test_safe_rendering_and_bridge(self):
        js = (CODE / 'dashboard/app.js').read_text()
        viewer = (CODE / 'hold3d/viewer.js').read_text()
        self.assertNotIn('innerHTML', js)
        self.assertNotIn('localStorage', js)
        self.assertRegex(js, r'(?:event|e)\.origin\s*!==\s*location\.origin')
        self.assertRegex(viewer, r'(?:event|e)\.origin\s*!==\s*location\.origin')
        self.assertRegex(viewer, r'(?:event|e)\.source\s*!==\s*window\.parent')
        for message in ('cargo:face', 'cargo:context', 'cargo:focus-marker', 'cargo:select-marker'):
            self.assertIn(message, js)
            self.assertIn(message, viewer)

    def test_original_background_and_location_ui(self):
        import base64
        legacy = (CODE.parents[1] / 'index.html').read_text()
        section = legacy[legacy.index('<div class="ocean-background"'):]
        embedded = re.search(r'src="data:image/jpeg;base64,([^"]+)"', section)
        self.assertIsNotNone(embedded)
        self.assertEqual(base64.b64decode(embedded[1]), (CODE / 'dashboard/ocean-background.jpg').read_bytes())
        html = (CODE / 'dashboard/index.html').read_text()
        self.assertNotIn('class="hero"', html)
        for name in ('openModel', 'modelDialog', 'modelError', 'detailViewer', 'locationMap', 'vesselSelect', 'holdSelect', 'calibrationCanvas', 'saveTreatment', 'filterStart', 'filterEnd'):
            self.assertIn(f'id="{name}"', html)
        self.assertIn('Chưa định vị', html)
        self.assertIn('không chọn bốn góc ảnh', html)

    def test_javascript_syntax(self):
        for relative in ('dashboard/app.js', 'hold3d/viewer.js'):
            result = subprocess.run(['node', '--input-type=module', '--check'],
                                    input=(CODE / relative).read_text(),
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
