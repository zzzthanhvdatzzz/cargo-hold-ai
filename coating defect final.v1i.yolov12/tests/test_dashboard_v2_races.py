"""Focused V2 browser races against real API + disposable SQLite (no real YOLO).

Run: /tmp/cargo-v2-browser-venv/bin/python -m pytest -q tests/test_dashboard_v2_races.py
Only image decoding and fetch delivery are gated; API responses are genuine.
The unrelated, concurrently developed 3D viewer is replaced by an empty iframe.
No sleeps, live server, production credentials, or production records are used.
"""
from io import BytesIO
from pathlib import Path
import sys
from urllib.parse import urlsplit

import pytest
from PIL import Image
from fastapi.testclient import TestClient
from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_dashboard_v2_browser import TwoPointModel, browser_json, current_hold, map_click
from auth_store import AuthStore
import server


GATES = r"""(() => {
  const fetch = window.fetch.bind(window), NativeImage = window.Image;
  const g = window.__race = {rules: [], pending: [], images: [], delayImage: false};
  g.hold = needle => g.rules.push(needle);
  window.fetch = async (...args) => {
    const url = String(args[0]), index = g.rules.findIndex(s => url.includes(s));
    const held = index >= 0;
    if (held) g.rules.splice(index, 1);
    const response = await fetch(...args);
    if (!held) return response;
    // Consume the real response before gating its delivery to the application.
    const data = await response.json();
    return new Promise(resolve => g.pending.push({url, release: () => resolve({
      ok: response.ok, status: response.status, json: async () => data
    })}));
  };
  g.release = needle => {
    const i = g.pending.findIndex(p => p.url.includes(needle));
    if (i < 0) throw Error('No held request: '+needle);
    g.pending.splice(i, 1)[0].release();
  };
  window.Image = class extends NativeImage {
    constructor(...args) {
      super(...args);
      this.addEventListener('load', event => {
        if (g.delayImage && this.src.startsWith('blob:')) {
          event.stopImmediatePropagation();
          const handler = this.onload;
          g.images.push(() => handler.call(this, event));
        }
      }, true);
    }
  };
})();"""


def png(width=100, height=80, color='white'):
    out = BytesIO()
    Image.new('RGB', (width, height), color).save(out, format='PNG')
    return out.getvalue()


class SwitchModel(TwoPointModel):
    empty = False

    def predict(self, source, conf, verbose):
        result = super().predict(source, conf, verbose)
        if self.empty:
            result[0].boxes = []
        return result


@pytest.fixture(scope='module')
def chromium():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        yield browser
        browser.close()


@pytest.fixture
def ui(tmp_path, monkeypatch, chromium):
    store = AuthStore(tmp_path / 'private')
    model = SwitchModel()
    monkeypatch.setattr(server, '_store', store)
    monkeypatch.setattr(server, '_state', {'model': model, 'path': 'race-synthetic.pt', 'error': ''})
    password = (store.directory / 'ADMIN_LOGIN.txt').read_text().splitlines()[1][10:]
    origin = 'http://cargo-v2-races.test'
    errors, scans, failures = [], [], []
    with TestClient(server.app, base_url=origin) as api:
        context = chromium.new_context(viewport={'width': 1440, 'height': 1000})
        context.add_init_script(GATES)

        def route_request(route):
            req = route.request
            if urlsplit(req.url).path.startswith('/hold3d/'):
                route.fulfill(status=200, content_type='text/html', body='<!doctype html><title>Viewer outside race-test scope</title>')
                return
            api.cookies.clear()
            response = api.request(req.method, req.url, headers=req.all_headers(), content=req.post_data_buffer)
            if '/api/' in req.url and response.status_code >= 400 and not req.url.endswith('/api/session'):
                failures.append((req.method, req.url, response.status_code, response.text[:200]))
            if req.method == 'POST' and req.url.endswith('/api/inspections') and response.status_code == 200:
                scans.append(response.json())
            route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

        context.route(origin + '/**', route_request)
        page = context.new_page()
        page.set_default_timeout(15000)
        page.on('pageerror', lambda error: errors.append(str(error)))
        try:
            page.goto(origin)
            page.locator('#openLogin').click()
            page.locator('[name=password]').fill(password)
            page.locator('#loginSubmit').click()
            expect(page.locator('#workspace')).to_be_visible()
            page.locator('[data-tab=fleet]').click()
            page.locator('#vesselName').fill('SYNTHETIC RACE VESSEL')
            page.locator('#vesselForm button[type=submit]').click()
            expect(page.locator('#fleetStatus')).to_contain_text('Đã lưu tàu')
            page.locator('#holdName').fill('Synthetic hold')
            page.locator('#holdForm button[type=submit]').click()
            expect(page.locator('#fleetStatus')).to_contain_text('Đã lưu hầm')
            h = current_hold(page)
            page.locator('[data-tab=home]').click()
            yield page, model, scans, h
            assert not errors, errors
            assert not failures, failures
        finally:
            context.close()


def upload(page, name='baseline.png', data=None):
    page.locator('#scanFile').set_input_files({'name': name, 'mimeType': 'image/png', 'buffer': data or png()})


def scan(page, scans):
    count = len(scans)
    page.locator('#scanButton').click()
    expect(page.locator('#scanStatus')).to_contain_text('Đã lưu hồ sơ')
    assert len(scans) == count + 1
    return scans[-1]


def mapped_baseline(page, scans):
    upload(page)
    record = scan(page, scans)
    page.locator('#findingsList > .finding-item').first.click()
    expect(page.locator('#findingDialog')).to_be_visible()
    map_click(page, .2, .75)
    page.locator('#saveLocation').click()
    expect(page.locator('#detailStatus')).to_contain_text('Đã lưu tọa độ')
    record = browser_json(page, '/api/inspections/' + record['id'])
    location_id = record['detections'][0]['location_id']
    return record, location_id


def release(page, needle):
    # Release the exact captured response, then allow its awaited JSON and UI
    # continuation to finish at a browser rendering boundary, not a timed sleep.
    page.evaluate("""async needle => {
      __race.release(needle);
      await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    }""", needle)


def wait_held(page, needle):
    page.wait_for_function('needle => __race.pending.some(p => p.url.includes(needle))', arg=needle)


@pytest.mark.parametrize('notify_change', [True, False], ids=['change-token', 'file-identity'])
def test_replaced_file_during_calibration_decode_cannot_restore_old_preview(ui, notify_change):
    page, _, scans, _ = ui
    upload(page, 'old-image.png', png(100, 80, 'red'))
    page.evaluate('__race.delayImage = true')
    page.locator('#openCalibration').click()
    page.wait_for_function('__race.images.length === 1')
    expect(page.locator('#calibrationDialog')).not_to_be_visible()
    if notify_change:
        upload(page, 'new-image.png', png(200, 100, 'blue'))
    else:
        # Deliberately do not emit change: isolate the File identity guard
        # independently of calibrationToken invalidation.
        page.evaluate('''bytes => {
          const transfer = new DataTransfer();
          transfer.items.add(new File([new Uint8Array(bytes)], 'new-image.png', {type:'image/png'}));
          document.querySelector('#scanFile').files = transfer.files;
        }''', list(png(200, 100, 'blue')))
    page.evaluate('__race.delayImage = false')
    page.locator('#openCalibration').click()
    expect(page.locator('#calibrationDialog')).to_be_visible()
    assert page.locator('#calibrationCanvas').evaluate('c => [c.width,c.height]') == [200, 100]
    page.evaluate('async () => { __race.images.shift()(); await Promise.resolve(); }')
    assert page.locator('#calibrationCanvas').evaluate('c => [c.width,c.height]') == [200, 100]
    # Save real UI correspondences, then inspect the API-persisted calibration:
    # the old decode must not be paired with the newly selected upload.
    canvas = page.locator('#calibrationCanvas')
    bounds = canvas.bounding_box()
    corners = [(1, 1), (199, 1), (199, 99), (1, 99)]
    for x, y in corners:
        canvas.click(position={'x': x / 200 * bounds['width'], 'y': y / 100 * bounds['height']})
    for i, (x, y) in enumerate(corners):
        page.locator('#cal-u-' + str(i)).fill(str(x / 200))
        page.locator('#cal-v-' + str(i)).fill(str(1 - y / 100))
    page.locator('#saveCalibration').click()
    expect(page.locator('#calibrationStatus')).to_contain_text('4 mốc')
    record = scan(page, scans)
    assert record['filename'] == 'new-image.png'
    assert (record['width'], record['height']) == (200, 100)
    assert all(d.get('location') for d in record['detections']), record


def test_older_statistics_filter_response_cannot_overwrite_newer(ui):
    page, _, scans, _ = ui
    upload(page)
    scan(page, scans)
    page.locator('[data-tab=reports]').click()
    expect(page.locator('#statsBody .kpi strong').nth(1)).to_have_text('2')
    page.locator('#filterFace').select_option('floor')
    page.evaluate('__race.hold("/api/statistics?")')
    page.locator('#applyFilters').click()
    wait_held(page, '/api/statistics?')
    page.locator('#filterFace').select_option('aft')
    page.locator('#applyFilters').click()
    expect(page.locator('#statsBody .kpi strong').nth(1)).to_have_text('0')
    release(page, '/api/statistics?')
    expect(page.locator('#statsBody .kpi strong').nth(1)).to_have_text('0')
    expect(page.locator('#filterFace')).to_have_value('aft')
    expect(page.locator('#statsBody .charts .bar-row').filter(has_text='Đáy hầm').locator('strong')).to_have_text('0')


@pytest.mark.parametrize('source', ['location-history', 'history-card', 'location-open'])
def test_delayed_history_record_after_logout_cannot_reopen_findings(ui, source):
    page, _, scans, _ = ui
    baseline, _ = mapped_baseline(page, scans)
    needle = '/api/inspections/' + baseline['id']
    page.evaluate('__race.hold(' + repr(needle) + ')')
    if source == 'location-history':
        page.locator('#locationHistory').get_by_role('button', name='Xem ảnh lần này').click()
    elif source == 'history-card':
        page.locator('#closeFinding').click()
        page.locator('[data-tab=history]').click()
        page.locator('#historyRows .history-card').get_by_role('button', name='Mở kết quả').click()
    else:
        page.locator('#closeFinding').click()
        page.locator('#locationsList .finding-item').first.click()
    wait_held(page, needle)
    # The location-history dialog is modal; close via its actual close control
    # before pressing logout while the held callback is still outstanding.
    if page.locator('#findingDialog').is_visible():
        page.locator('#closeFinding').click()
    page.locator('#logout').click()
    expect(page.locator('#landing')).to_be_visible()
    release(page, needle)
    expect(page.locator('#landing')).to_be_visible()
    expect(page.locator('#workspace')).not_to_be_visible()
    expect(page.locator('#findingDialog')).not_to_be_visible()
    expect(page.locator('#findingsList')).to_be_empty()
    expect(page.locator('#locationHistory')).to_be_empty()
    assert page.locator('#detailViewer').get_attribute('src') is None


def test_zero_detection_rescan_never_auto_cleans_and_manual_event_uses_rescan_image(ui):
    page, model, scans, h = ui
    baseline, location_id = mapped_baseline(page, scans)
    page.locator('#closeFinding').click()
    page.locator('#baselineSelect').select_option(baseline['id'])
    model.empty = True
    upload(page, 'after-cleaning.png', png(100, 80, 'blue'))
    rescan = scan(page, scans)
    assert rescan['id'] != baseline['id'] and rescan['count'] == 0
    assert location_id in rescan['rescan']['not_observed_location_ids'], rescan
    detail = browser_json(page, '/api/locations/' + location_id)
    assert detail['status'] == 'open', detail  # EXPLICIT: no automatic clean confirmation.
    assert not detail['events'], detail
    locations = browser_json(page, '/api/locations?hold_id=' + h['id'])['locations']
    assert all(l['status'] != 'confirmed_clean' for l in locations), locations
    expect(page.locator('#findingsList')).to_contain_text('Không thấy lại chưa chứng minh sạch')
    page.locator(f'#findingsList button[data-location-id="{location_id}"]').click()
    expect(page.locator('#findingDialog')).to_be_visible()
    expect(page.locator('#locationHistory')).to_contain_text('Còn tồn tại')
    page.locator('#treatmentStatus').select_option('confirmed_clean')
    page.locator('#treatmentNote').fill('Synthetic manual review of the new rescan; not automatic AI clearance.')
    page.locator('#saveTreatment').click()
    expect(page.locator('#detailStatus')).to_contain_text('Đã lưu ghi nhận')
    detail = browser_json(page, '/api/locations/' + location_id)
    assert detail['status'] == 'confirmed_clean'
    assert len(detail['events']) == 1
    assert detail['events'][0]['inspection_id'] == rescan['id'], detail
    assert detail['events'][0]['inspection_id'] != baseline['id']
    evidence_url = '/api/inspections/' + rescan['id'] + '/image'
    assert urlsplit(page.locator('#locationHistory img[alt="Ảnh xác nhận xử lý"]').get_attribute('src')).path == evidence_url
    expect(page.locator('#locationHistory').get_by_role('link', name='Ảnh bằng chứng')).to_have_attribute('href', evidence_url)
    expect(page.locator('#locationHistory img[alt="Ảnh tại vị trí"]')).to_have_attribute(
        'src', '/api/inspections/' + baseline['id'] + '/image')
    page.locator('#closeFinding').click()
    page.locator('[data-tab=history]').click()
    card = page.locator('#historyRows .history-card').filter(has_text='after-cleaning.png')
    expect(card.locator('img.thumbnail')).to_have_attribute('src', evidence_url)
    assert card.locator('img.thumbnail').evaluate('async im => {await im.decode(); return im.naturalWidth}') == 100
    # Reopen persisted location history to prove event evidence survives another GET.
    page.locator('[data-tab=home]').click()
    page.locator(f'#locationsList .finding-item[data-location-id="{location_id}"]').click()
    assert urlsplit(page.locator('#locationHistory img[alt="Ảnh xác nhận xử lý"]').get_attribute('src')).path == evidence_url
    assert page.locator('#locationHistory img[alt="Ảnh xác nhận xử lý"]').evaluate(
        'async im => {await im.decode(); return im.naturalHeight}') == 80
    expect(page.locator('#locationHistory')).to_contain_text('Đã xác nhận sạch')
    assert len(browser_json(page, '/api/locations/' + location_id)['events']) == 1
    assert len(scans) == 2
    assert not any(d.get('location') for d in rescan['detections'])


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
