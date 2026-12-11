"""Offline Chromium + real FastAPI/temporary SQLite regression for inspection V2.

Run with Playwright and API deps, e.g.:
PYTHONPATH=/tmp/cargo-v2-test-deps-py315 PLAYWRIGHT_BROWSERS_PATH=/tmp/cargo-v2-browser-bin \
  .venv/bin/python tests/test_dashboard_v2_browser.py

No network server, production database, credentials, or real YOLO are used.
All geometry is SYNTHETIC: the 100x80 fixture depicts a known planar surface;
its identity/inverted-Y correspondence is not evidence of real flycam accuracy.
"""
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright, expect
from test_inspection_api import Scalar, image
import server
from auth_store import AuthStore


class TwoPointModel:
    names = {0: 'surface_rust', 1: 'oil_marks'}

    def predict(self, source, conf, verbose):
        boxes = [SimpleNamespace(cls=[Scalar(cls)], conf=[Scalar(.91)],
                                 xyxy=[Scalar(box)])
                 for cls, box in [(0, [15, 15, 25, 25]), (1, [65, 55, 75, 65])]]
        return [SimpleNamespace(names=self.names, boxes=boxes)]


def browser_json(page, path):
    result = page.evaluate("""async path => {
        const r = await fetch(path); return {status:r.status, data:await r.json()};
    }""", path)
    assert result['status'] == 200, result
    return result['data']


def current_hold(page):
    hold_id = page.locator('#holdSelect').input_value()
    fleet = browser_json(page, '/api/vessels')['vessels']
    return next(h for v in fleet for h in v['holds'] if h['id'] == hold_id)


def map_click(page, u, v):
    canvas = page.locator('#locationMap')
    width, height = canvas.evaluate('(c)=>[c.width,c.height]')
    bounds = canvas.bounding_box()
    canvas.click(position={'x': (35 + u * (width - 60)) / width * bounds['width'],
                           'y': (20 + (1-v) * (height - 50)) / height * bounds['height']})


def no_overflow(page):
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), page.evaluate(
        '({width:innerWidth,scroll:document.documentElement.scrollWidth})')


def main():
    artifacts = Path('/tmp/cargo-v2-browser-artifacts')
    artifacts.mkdir(exist_ok=True)
    original_store, original_state = server._store, server._state
    with tempfile.TemporaryDirectory(prefix='cargo-v2-e2e-') as directory:
        store = AuthStore(Path(directory) / 'private')
        # This file is generated inside this temporary test directory only.
        password = (store.directory / 'ADMIN_LOGIN.txt').read_text().splitlines()[1][10:]
        server._store = store
        server._state = {'model': TwoPointModel(), 'path': 'synthetic-test.pt', 'error': ''}
        legacy_id = 'a' * 32
        store.save('admin', {'id': legacy_id, 'created_at': datetime.now(timezone.utc).isoformat(),
                   'face': 'aft', 'filename': 'legacy-before-v2.png', 'count': 0,
                   'conclusion': 'Synthetic legacy fixture', 'source': 'manual_face',
                   'width': 100, 'height': 80, 'detections': [], 'conf': .25,
                   'model': 'legacy-test.pt', 'image_url': '/api/inspections/'+legacy_id+'/image'}, image())
        origin = 'http://cargo-v2-e2e.test'
        try:
            with TestClient(server.app, base_url=origin) as api, sync_playwright() as pw:
                browser = pw.chromium.launch(headless=True, args=[
                    '--enable-webgl', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
                context = browser.new_context(viewport={'width': 1440, 'height': 1000})
                errors, failed_api, scans = [], [], []

                def route_request(route):
                    req = route.request
                    api.cookies.clear()  # Only browser cookies may authenticate requests.
                    response = api.request(req.method, req.url, headers=req.all_headers(),
                                           content=req.post_data_buffer)
                    if '/api/' in req.url and response.status_code >= 400:
                        failed_api.append((req.method, req.url, response.status_code, response.text[:300]))
                    if req.method == 'POST' and req.url.endswith('/api/inspections') and response.status_code == 200:
                        scans.append(response.json())
                    route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

                context.route(origin + '/**', route_request)
                page = context.new_page()
                page.set_default_timeout(15000)
                page.on('pageerror', lambda error: errors.append(str(error)))
                try:
                    page.goto(origin)
                    expect(page.locator('#landing')).to_be_visible()
                    page.locator('#openLogin').click()
                    page.locator('[name=password]').fill(password)
                    page.locator('#loginSubmit').click()
                    expect(page.locator('#workspace')).to_be_visible()
                    expect(page.locator('#modelStatus')).to_contain_text('synthetic-test.pt')
                    assert any(cookie['httpOnly'] for cookie in context.cookies())
                    print('PASS: isolated real API login/cookie and protected workspace', flush=True)

                    # Create unknown dimensions rather than claiming illustrative geometry is measured.
                    page.locator('[data-tab=fleet]').click()
                    page.locator('#vesselName').fill('SYNTHETIC TEST VESSEL')
                    page.locator('#vesselType').fill('Research fixture only')
                    page.locator('#vesselForm button[type=submit]').click()
                    expect(page.locator('#fleetStatus')).to_contain_text('Đã lưu tàu')
                    page.locator('#holdName').fill('Synthetic forward hold')
                    page.locator('#holdPosition').fill('Hầm trước')
                    page.locator('#holdForm button[type=submit]').click()
                    expect(page.locator('#fleetStatus')).to_contain_text('Đã lưu hầm')
                    h = current_hold(page)
                    assert h['length'] is None and h['width'] is None and h['height'] is None, h
                    expect(page.locator('#holdSpecs')).to_contain_text('Chưa khai báo')
                    expect(page.frame_locator('#holdViewer').locator('#faceSpecs')).to_contain_text('Chưa khai báo')
                    page.locator('#vesselName').fill('SYNTHETIC TEST VESSEL UPDATED')
                    page.locator('#updateVessel').click()
                    expect(page.locator('#vesselSelect option:checked')).to_contain_text('UPDATED')
                    for selector, value in [('#holdLength', '20'), ('#holdWidth', '10'), ('#holdHeight', '8')]:
                        page.locator(selector).fill(value)
                    page.locator('#holdForm details').evaluate('(d)=>d.open=true')
                    page.locator('#map-fore-width').fill('12')
                    page.locator('#updateHold').click()
                    expect(page.locator('#holdSpecs')).to_contain_text('20 m')
                    h = current_hold(page)
                    assert h['length'] == 20 and h['width'] == 10 and h['height'] == 8, h
                    page.locator('[data-tab=home]').click()
                    frame = page.frame_locator('#holdViewer')
                    expect(frame.locator('#notice')).to_contain_text('Đáy hầm', timeout=30000)
                    expect(frame.locator('#geometryNotice')).to_have_text('')
                    assert page.locator('#mapNotice, .safety, #faceSpecs').count() == 0
                    expect(frame.locator('.viewport > #faceSpecs')).to_be_visible()
                    assert frame.locator('#faceSpecs').evaluate('(el)=>{const a=el.getBoundingClientRect(),b=el.closest(".viewport").getBoundingClientRect();return a.left>=b.left&&a.right<=b.right&&a.top>=b.top&&a.bottom<=b.bottom}')
                    for face, label, width, vertical, height in [('floor','Đáy hầm','10 m','Dọc','20 m'),('fore','Vách trước','12 m','Cao','8 m'),('aft','Vách sau','10 m','Cao','8 m'),('port','Vách trái','20 m','Cao','8 m'),('starboard','Vách phải','20 m','Cao','8 m')]:
                        page.locator('[data-face='+face+']').click()
                        expect(frame.locator('#faceSpecs dd')).to_have_text([label,width,height])
                        expect(frame.locator('#faceSpecs dt')).to_have_text(['Mặt đang chọn','Ngang',vertical])
                    page.locator('[data-face=fore]').click()
                    expect(frame.locator('#notice')).to_contain_text('Vách trước')
                    page.locator('[data-face=floor]').click()
                    expect(frame.locator('#scene canvas')).to_be_visible()
                    print('PASS: vessel/hold create+update, null dimensions, viewer surface focus', flush=True)

                    page.locator('#scanFile').set_input_files({'name': 'synthetic-planar.png', 'mimeType':'image/png', 'buffer':image()})
                    page.locator('#scanButton').click()
                    expect(page.locator('#scanStatus')).to_contain_text('Đã lưu hồ sơ')
                    expect(page.locator('#findingCount')).to_have_text('2')
                    assert scans and len(scans[-1]['detections']) == 2
                    first_id = scans[-1]['id']
                    assert all(not d.get('location') and not d.get('location_id') for d in scans[-1]['detections']), scans[-1]
                    assert browser_json(page, '/api/locations?hold_id='+h['id'])['locations'] == []
                    print('PASS: uncalibrated scan keeps both detections unmapped', flush=True)

                    # Explicit manual coordinates on a synthetic plane; two distinct points, same face.
                    for index, (u, v) in enumerate([(.2, .75), (.7, .25)]):
                        page.locator('#findingsList > .finding-item').nth(index).click()
                        expect(page.locator('#findingDialog')).to_be_visible()
                        page.wait_for_function('document.querySelector("#evidenceCanvas").width === 100')
                        expect(page.locator('#detailCoordinates')).to_contain_text('Chưa định vị')
                        map_click(page, u, v)
                        page.locator('#saveLocation').click()
                        expect(page.locator('#detailStatus')).to_contain_text('Đã lưu tọa độ')
                        saved = browser_json(page, '/api/inspections/'+first_id)['detections'][index]['location']
                        # Browser mouse coordinates are device-pixel rounded; verify within
                        # 0.5% rather than falsely claiming a click is metrology.
                        assert abs(saved['u']-u) < .005 and abs(saved['v']-v) < .005, saved
                        expect(page.locator('#detailCoordinates')).to_contain_text('u '+format(saved['u'], '.4f'))
                        if index == 0:
                            page.locator('#treatmentStatus').select_option('treated')
                            page.locator('#treatmentNote').fill('Synthetic test: scrubbed; awaiting visual reinspection.')
                            page.locator('#saveTreatment').click()
                            expect(page.locator('#detailStatus')).to_contain_text('Đã lưu ghi nhận')
                            expect(page.locator('#locationHistory')).to_contain_text('Synthetic test: scrubbed')
                        page.locator('#closeFinding').click()
                        expect(page.locator('#findingsList > .finding-item').nth(index)).to_contain_text('u '+format(saved['u'], '.3f'))
                    locations = browser_json(page, '/api/locations?hold_id='+h['id'])['locations']
                    assert len(locations) == 2 and len({l['id'] for l in locations}) == 2, locations
                    assert all(l['face'] == 'floor' for l in locations)
                    print('PASS: two manual locations, large evidence, treatment note and persisted history', flush=True)

                    # Test source-checked iframe marker-selection bridge. A real DOM marker control,
                    # if supplied by the viewer, is preferred over synthesizing the bridge message.
                    marker_id = locations[0]['id']
                    marker_button = frame.locator('[data-marker-id="'+marker_id+'"]')
                    if marker_button.count():
                        marker_button.click()
                        marker_mode = 'real accessible viewer marker click'
                    else:
                        page.locator('#holdViewer').evaluate('(f,id)=>f.contentWindow.eval(`parent.postMessage({type:"cargo:select-marker",id:${JSON.stringify(id)}},location.origin)`) ', marker_id)
                        marker_mode = 'iframe-source marker bridge (raycast not asserted)'
                    expect(page.locator('#findingDialog')).to_be_visible()
                    expect(page.locator('#locationHistory img[alt="Ảnh tại vị trí"]')).to_have_count(1)
                    expect(page.locator('#detailCoordinates')).not_to_contain_text('Chưa định vị')
                    page.locator('#closeFinding').click()
                    print('PASS: '+marker_mode+' opens evidence and location history', flush=True)

                    # Four known fixture correspondences, NOT guessed corners of a real flycam image.
                    page.locator('#baselineSelect').select_option(first_id)
                    page.locator('#openCalibration').click()
                    calibration = page.locator('#calibrationCanvas')
                    expect(page.locator('#calibrationDialog')).to_be_visible()
                    corners = [(1,1),(99,1),(99,79),(1,79)]
                    bounds = calibration.bounding_box()
                    for x, y in corners:
                        calibration.click(position={'x':x/100*bounds['width'], 'y':y/80*bounds['height']})
                    for index, (x, y) in enumerate(corners):
                        page.locator('#cal-u-'+str(index)).fill(str(x/100))
                        page.locator('#cal-v-'+str(index)).fill(str(1-y/80))
                    page.locator('#saveCalibration').click()
                    expect(page.locator('#calibrationStatus')).to_contain_text('4 mốc')
                    page.locator('#scanButton').click()
                    expect(page.locator('#scanStatus')).to_contain_text('chờ xác nhận thủ công')
                    rescan = scans[-1]
                    assert rescan['id'] != first_id and rescan.get('rescan'), rescan
                    assert set(rescan['rescan']['matched_location_ids']) == {l['id'] for l in locations}, rescan
                    assert all(d.get('location_id') for d in rescan['detections'])
                    after = browser_json(page, '/api/locations?hold_id='+h['id'])['locations']
                    assert len(after) == 2, after
                    assert not any(l['status'] == 'confirmed_clean' for l in after), after
                    print('PASS: calibrated rescan matches both fixture coordinates without auto-confirming clean', flush=True)

                    page.locator('[data-tab=history]').click()
                    expect(page.locator('#historyRows .history-card')).to_have_count(3)
                    expect(page.locator('#historyRows')).to_contain_text('legacy-before-v2.png')
                    expect(page.locator('#historyRows .thumbnail')).to_have_count(3)
                    page.locator('#historyRows .history-card').filter(has_text='legacy-before-v2.png').get_by_role('button').click()
                    expect(page.locator('#findingContext')).to_contain_text('legacy-before-v2.png')
                    page.locator('[data-tab=reports]').click()
                    expect(page.locator('#statsBody .kpi')).to_have_count(4)
                    expect(page.locator('#statsBody .charts')).to_contain_text('Theo loại')
                    expect(page.locator('#statsBody .charts > section').nth(0).locator('.bar-row')).to_have_count(2)
                    expect(page.locator('#statsBody .charts > section').nth(1)).to_contain_text('Đáy hầm')
                    page.locator('#filterFace').select_option('aft')
                    page.locator('#applyFilters').click()
                    expect(page.locator('#statsBody .kpi strong').nth(1)).to_have_text('0')
                    page.locator('#filterFace').select_option('floor')
                    page.locator('#filterStart').fill('2000-01-01')
                    page.locator('#filterEnd').fill('2099-12-31')
                    page.locator('#applyFilters').click()
                    expect(page.locator('#statsBody .kpi strong').nth(1)).to_have_text('4')
                    page.locator('#reportSelect').select_option(first_id)
                    expect(page.locator('#reportBody .finding-item')).to_have_count(2)
                    print('PASS: legacy history remains accessible, thumbnails, statistics bars and face/date filters', flush=True)

                    page.set_viewport_size({'width':390, 'height':844})
                    for tab in ['home','history','reports','fleet','guide']:
                        page.locator('[data-tab='+tab+']').click()
                        no_overflow(page)
                    page.locator('[data-tab=home]').click()
                    page.locator('[data-face=floor]').click()
                    page.locator('#locationsList .finding-item').first.click()
                    expect(page.locator('#findingDialog')).to_be_visible()
                    no_overflow(page)
                    page.screenshot(path=str(artifacts/'mobile-detail.png'), full_page=True)
                    page.locator('#closeFinding').click()
                    page.set_viewport_size({'width':1440, 'height':1000})
                    page.screenshot(path=str(artifacts/'workspace.png'), full_page=True)
                    page.reload()
                    expect(page.locator('#workspace')).to_be_visible()
                    expect(page.locator('#locationsList .finding-item')).to_have_count(2)
                    page.locator('#logout').click()
                    expect(page.locator('#landing')).to_be_visible()
                    assert page.evaluate('async()=> (await fetch("/api/locations")).status') == 401
                    assert not errors, errors
                    unexpected = [failure for failure in failed_api if failure[2] != 401]
                    assert not unexpected, unexpected
                    print('PASS: mobile390 no overflow, session reload persistence, logout401, no browser JS errors', flush=True)
                    print('Artifacts: '+str(artifacts), flush=True)
                except Exception:
                    page.screenshot(path=str(artifacts/'failure.png'), full_page=True)
                    (artifacts/'failure-context.json').write_text(json.dumps({'errors':errors,'failed_api':failed_api,'url':page.url}, ensure_ascii=False, indent=2))
                    raise
                finally:
                    browser.close()
        finally:
            server._store, server._state = original_store, original_state


if __name__ == '__main__':
    main()
"""Potential markers generated by synthetic coordinates are not surveyed positions."""
