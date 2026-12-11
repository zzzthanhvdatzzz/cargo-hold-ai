"""Small independent offline checks for the operational inspection dashboard."""
from html.parser import HTMLParser
from pathlib import Path
import re
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / 'CargoHold_AI_Project/code/dashboard'


class Document(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.ids, self.scripts = [], []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if 'id' in values:
            self.ids.append(values['id'])
        if tag == 'script':
            self.scripts.append(values)


class OperationalDashboardTests(unittest.TestCase):
    def setUp(self):
        self.html = (DASHBOARD / 'index.html').read_text()
        self.js = (DASHBOARD / 'app.js').read_text()
        self.doc = Document(self.html)

    def test_unique_ids_and_javascript_references(self):
        self.assertEqual(len(self.doc.ids), len(set(self.doc.ids)), 'Duplicate DOM IDs')
        # Only literal single-ID selectors; generated calibration inputs are checked in browser.
        literal_ids = set(re.findall(r"\$\('#([a-zA-Z][\w-]*)'\)", self.js))
        self.assertFalse(literal_ids - set(self.doc.ids), 'JavaScript references missing DOM IDs')
        for identifier in ['holdViewer', 'vesselSelect', 'holdSelect', 'holdSpecs',
                           'scanButton', 'locationMap', 'calibrationCanvas', 'locationHistory',
                           'filterFace', 'filterStart', 'filterEnd', 'statsBody']:
            self.assertIn(identifier, self.doc.ids)

    def test_origin_source_guards_safe_rendering_and_local_modules(self):
        self.assertIn('e.origin!==location.origin', self.js)
        self.assertIn("e.source===$('#holdViewer').contentWindow", self.js)
        self.assertIn("e.source===$('#detailViewer').contentWindow", self.js)
        self.assertNotIn('innerHTML', self.js)
        self.assertNotIn('localStorage', self.js)
        self.assertTrue(all(s.get('type') == 'module' and s.get('src', '').startswith('/dashboard-assets/')
                            for s in self.doc.scripts))
        self.assertNotIn('glass.css', self.html)
        self.assertNotIn('ocean-background', self.html)

    @unittest.skipUnless(shutil.which('node'), 'node needed to check ES module syntax')
    def test_dashboard_javascript_parses(self):
        result = subprocess.run(['node', '--input-type=module', '--check'], input=self.js,
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
