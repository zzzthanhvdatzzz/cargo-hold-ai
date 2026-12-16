"""Kiểm tra tĩnh mô hình 3D, không cần GPU hoặc mô hình YOLO.
Chạy: python3 CargoHold_AI_Project/code/test_hold3d.py
"""
import ast
import re
import subprocess
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent.parent
VIEW = CODE / 'hold3d'


class Hold3DTests(unittest.TestCase):
    def test_local_assets(self):
        html = (VIEW / 'index.html').read_text()
        js = (VIEW / 'viewer.js').read_text()
        for name in ('viewer.js', 'vendor/three.module.js', 'vendor/OrbitControls.js', 'vendor/LICENSE'):
            self.assertTrue((VIEW / name).is_file(), name)
        self.assertNotRegex(html, r'(?:src|href)=[\"\']https?://')
        self.assertIn('"three":"./vendor/three.module.js"', html)
        ids = set(re.findall(r'id="([^"]+)"', html))
        for name in re.findall(r"getElementById\('([^']+)'\)", js):
            self.assertIn(name, ids)

    def test_integration(self):
        app_js = (CODE / 'dashboard/app.js').read_text()
        source = (ROOT / 'server.py').read_text()
        ast.parse(source)
        self.assertIn("src='/hold3d/", app_js)
        self.assertRegex(source, r'''app\.mount\(['"]\/hold3d['"], StaticFiles\(''')
        self.assertIn('CargoHold_AI_Project/code/hold3d', source)
        self.assertRegex(source, r'''@app\.post\(['"]/api/predict['"]\)''')
        self.assertIn('CargoHold_AI_Project/code/dashboard', source)

    def test_geometry_and_disclaimer(self):
        js = (VIEW / 'viewer.js').read_text()
        html = (VIEW / 'index.html').read_text()
        self.assertNotIn('selectHold', js)
        self.assertIn('Hình hộp quy ước', html)
        self.assertIn('không phải bản vẽ khảo sát', html)
        self.assertIn('markerList', html)
        self.assertIn('cargo:context', js)
        self.assertIn('cargo:focus-marker', js)
        self.assertIn('cutawayVisible', js)
        self.assertIn('mapping.mjs', js)
        self.assertIn('requestFullscreen', js)
        self.assertIn('webglcontextlost', js)
        self.assertIn('allowfullscreen', (CODE / 'dashboard/index.html').read_text())
        for view in ('overview', 'top', 'front', 'side'):
            self.assertIn('id="' + view + '"', html)

    def test_javascript_syntax(self):
        try:
            subprocess.run(['node', '--input-type=module', '--check'],
                           input=(VIEW / 'viewer.js').read_text(), text=True, check=True,
                           capture_output=True)
        except FileNotFoundError:
            self.skipTest('Chưa có Node.js để kiểm tra cú pháp JavaScript')


if __name__ == '__main__':
    unittest.main()
