#!/usr/bin/env python3
"""Real Chromium UI integration; MOCK API, not backend/model end-to-end.
Run: /tmp/cargohold-browser-venv/bin/python tests/test_dashboard_browser.py
Dependencies: pip install playwright; playwright install chromium (isolated venv).
No server needed: Playwright serves application files from disk via route interception.
"""
import csv
import io
import json
import mimetypes
import os
from pathlib import Path
import struct
import zlib
from urllib.parse import urlparse
from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'CargoHold_AI_Project/code'
OUT = Path(os.environ.get('BROWSER_ARTIFACTS', '/tmp/cargohold-browser-artifacts'))
OUT.mkdir(parents=True, exist_ok=True)
ORIGIN = 'http://cargohold.test'

def png():
    def chunk(kind, data):
        return struct.pack('!I', len(data)) + kind + data + struct.pack('!I', zlib.crc32(kind + data) & 0xffffffff)
    rows = b''.join(b'\x00' + bytes([95, 65, 40]) * 320 for _ in range(200))
    return b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('!2I5B', 320, 200, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(rows)) + chunk(b'IEND', b'')

IMAGE = png()
(OUT / 'fixture.png').write_bytes(IMAGE)

def record(id, face='floor', count=1):
    return dict(id=id, created_at='2026-11-08T03:00:00Z', face=face, filename='=fixture.png' if count else 'clean.png', count=count, conclusion='Cần xác nhận hiện trường', source='manual_face', width=320, height=200, detections=[dict(id='det-1', cls='oil_marks', label_vi='Vết dầu', conf=.91, box=[40, 30, 160, 120], areaPct=16.875, severity='unverified')] if count else [], image_url=f'/api/inspections/{id}/image')

def main():
    auth = {'user': False, 'expire': False, 'model_fail': True}
    records = [record('older-clean', 'aft', 0)]
    results, errors, requests = [], [], []
    def passed(name):
        results.append(name)
        print('PASS:', name, flush=True)
    def route_handler(route):
        request = route.request
        path = urlparse(request.url).path
        if path.startswith('/api/'):
            requests.append({'method': request.method, 'path': path})
            status, data = 200, {}
            if path == '/api/login':
                credentials = request.post_data_json
                if credentials == {'username': 'admin', 'password': 'test-only-password'}:
                    auth['user'] = True
                    data = {'user': {'username': 'admin'}}
                else:
                    status, data = 401, {'detail': 'Sai tên đăng nhập hoặc mật khẩu'}
            elif not auth['user'] or auth['expire']:
                status, data = 401, {'detail': 'Phiên đăng nhập đã hết hạn'}
            elif path == '/api/session':
                data = {'user': {'username': 'admin'}}
            elif path == '/api/logout':
                auth['user'] = False
                data = {'ok': True}
            elif path == '/api/health':
                data = {'ok': True, 'model_ready': True, 'model': 'fixture.pt', 'classes': ['oil_marks']}
            elif path == '/api/models':
                data = {'models': [{'name': 'fixture.pt', 'size_mb': 1.2}], 'current': 'fixture.pt'}
            elif path == '/api/model' and request.method == 'POST':
                assert b'fixture.pt' in request.post_data_buffer
                if auth['model_fail']:
                    auth['model_fail'] = False
                    status, data = 500, {'detail': 'Không nạp được model kiểm thử'}
                else:
                    data = {'ok': True, 'model': 'fixture.pt'}
            elif path == '/api/inspections' and request.method == 'POST':
                body = request.post_data_buffer
                assert b'name="face"\r\n\r\nport' in body, 'scan must submit selected face'
                assert b'name="conf"\r\n\r\n0.25' in body
                assert b'fixture.png' in body
                data = record('scan-new', 'port')
                records.insert(0, data)
            elif path == '/api/inspections':
                data = {'inspections': records}
            elif path.endswith('/image'):
                route.fulfill(status=200, content_type='image/png', body=IMAGE)
                return
            elif path.startswith('/api/inspections/'):
                data = next(r for r in records if r['id'] == path.rsplit('/', 1)[-1])
            else:
                status, data = 404, {'detail': 'Unmocked API'}
            route.fulfill(status=status, json=data)
            return
        if path == '/':
            file = CODE / 'dashboard/index.html'
        elif path.startswith('/dashboard-assets/'):
            file = CODE / 'dashboard' / path.removeprefix('/dashboard-assets/')
        elif path.startswith('/hold3d/'):
            file = CODE / path.lstrip('/')
            if file.is_dir():
                file = file / 'index.html'
        else:
            route.fulfill(status=404, body='not found')
            return
        route.fulfill(status=200, content_type=mimetypes.guess_type(str(file))[0] or 'application/octet-stream', body=file.read_bytes())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, args=['--enable-webgl', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
        context = browser.new_context(viewport={'width': 1440, 'height': 1000}, device_scale_factor=1, accept_downloads=True)
        context.route(ORIGIN + '/**', route_handler)
        page = context.new_page()
        page.on('pageerror', lambda error: errors.append(str(error)))
        def screenshot(name):
            page.screenshot(path=str(OUT / (name + '.png')), full_page=True)
        def login():
            page.locator('#openLogin').click()
            page.locator('[name=password]').fill('test-only-password')
            page.locator('#loginSubmit').click()
            expect(page.locator('#workspace')).to_be_visible()
        try:
            page.goto(ORIGIN)
            expect(page.locator('#landing')).to_be_visible()
            expect(page.locator('#workspace')).to_be_hidden()
            screenshot('01-landing-desktop')
            passed('unauthenticated landing and protected workspace')
            page.locator('#openLogin').click()
            page.locator('[name=password]').fill('invalid')
            page.locator('#loginSubmit').click()
            expect(page.locator('#loginError')).to_contain_text('Sai tên')
            expect(page.locator('#workspace')).to_be_hidden()
            page.locator('[name=password]').fill('test-only-password')
            page.locator('#loginSubmit').click()
            expect(page.locator('#workspace')).to_be_visible()
            expect(page.locator('#accountName')).to_have_text('admin')
            expect(page.locator('#modelStatus')).to_contain_text('fixture.pt')
            passed('invalid and valid login with MOCK API contract')
            assert page.evaluate('getComputedStyle(document.body,"::before").backgroundImage.includes("ocean-background.jpg")')
            assert page.locator('.model-panel').evaluate('(e)=>getComputedStyle(e).backdropFilter.includes("blur")')
            page.locator('#openModel').click()
            expect(page.locator('#modelDialog')).to_be_visible()
            page.locator('#modelSelect').select_option('fixture.pt')
            page.locator('#loadModel').click()
            expect(page.locator('#modelError')).to_contain_text('Không nạp được')
            expect(page.locator('#modelDialog')).to_be_visible()
            page.locator('#loadModel').click()
            expect(page.locator('#modelDialog')).not_to_be_visible()
            passed('original background, Liquid Glass blur, visible model button and failed/successful model load')
            frame = page.frame_locator('#holdViewer')
            expect(frame.locator('#scene canvas')).to_be_visible()
            expect(frame.locator('#notice')).to_contain_text('Đáy hầm')
            webgl = frame.locator('canvas').evaluate('(c) => {const gl=c.getContext("webgl2");return {ok:!!gl&&!gl.isContextLost(),width:c.width,height:c.height,renderer:gl?.getParameter(gl.RENDERER)}}')
            assert webgl['ok'] and webgl['width'] > 0, webgl
            (OUT / 'webgl.json').write_text(json.dumps(webgl, indent=2))
            page.locator('[data-face=port]').click()
            expect(frame.locator('#notice')).to_contain_text('Vách trái')
            # Real same-origin iframe message exercises source and origin validation.
            frame.locator('body').evaluate('() => parent.postMessage({type:"cargo:select-face",face:"aft"},location.origin)')
            expect(page.locator('#currentFace')).to_have_text('Vách sau')
            page.evaluate('() => window.postMessage({type:"cargo:select-face",face:"fore"},location.origin)')
            expect(page.locator('#currentFace')).to_have_text('Vách sau')
            page.locator('[data-face=port]').click()
            screenshot('02-workspace-webgl')
            passed('real iframe WebGL, face highlighting and bidirectional postMessage; wrong source rejected')
            page.locator('#scanButton').click()
            expect(page.locator('#scanStatus')).to_contain_text('Vui lòng chọn ảnh')
            page.locator('#scanFile').set_input_files(str(OUT / 'fixture.png'))
            page.locator('#scanButton').click()
            expect(page.locator('#findingCount')).to_have_text('1')
            expect(page.locator('#scanStatus')).to_contain_text('Đã lưu hồ sơ')
            page.locator('.finding-item').click()
            expect(page.locator('#findingDialog')).to_be_visible()
            expect(page.locator('#detailTitle')).to_have_text('Vết dầu')
            expect(page.locator('#detailAssessment')).to_contain_text('91.0%')
            expect(page.locator('#detailAssessment')).to_contain_text('không phải diện tích vết bẩn thực')
            page.wait_for_function('document.querySelector("#evidenceCanvas").width === 320')
            pixels = page.locator('#evidenceCanvas').evaluate('(c) => {let g=c.getContext("2d"); return {base:[...g.getImageData(10,10,1,1).data],box:[...g.getImageData(40,40,1,1).data]}}')
            assert pixels['base'] == [95, 65, 40, 255], pixels
            assert pixels['box'] != pixels['base'], pixels
            expect(page.locator('#evidenceError')).to_be_hidden()
            expect(page.locator('#detailFaceLabel')).to_contain_text('Vách trái')
            detail = page.frame_locator('#detailViewer')
            expect(detail.locator('#notice')).to_contain_text('Vách trái')
            assert detail.locator('canvas').evaluate('(c)=>!!c.getContext("webgl2")&&!c.getContext("webgl2").isContextLost()')
            detail.locator('canvas').click(position={'x':100,'y':100})
            expect(detail.locator('#notice')).to_contain_text('Vách trái')
            detail.locator('body').evaluate('()=>parent.postMessage({type:"cargo:select-face",face:"aft"},location.origin)')
            expect(page.locator('#currentFace')).to_have_text('Vách trái')
            screenshot('03-finding-evidence')
            passed('finding opens real 3D surface view, explicit manual location and assessment; detail cannot change assigned face')
            passed('scan multipart selected face/conf, fixture findings, evidence image and drawn box')
            page.locator('#closeFinding').click()
            page.locator('[data-tab=guide]').click()
            expect(page.locator('#tab-guide')).to_be_visible()
            page.locator('[data-tab=history]').click()
            expect(page.locator('#historyRows tr')).to_have_count(2)
            page.locator('#historyRows tr').first.get_by_role('button', name='Báo cáo', exact=True).click()
            expect(page.locator('#reportBody')).to_contain_text('scan-new')
            expect(page.locator('#reportBody .image-coverage-value')).to_have_text('16.9%')
            expect(page.locator('#reportBody .image-decision')).to_contain_text('CÓ — Đề xuất vệ sinh')
            page.locator('#reportBody .per-finding-details > summary').click()
            expect(page.locator('.report-finding')).to_have_count(1)
            expect(page.locator('#reportBody .ring-number')).to_have_text('91.0%')
            expect(page.locator('#reportBody .extent-number')).to_have_text('16.88%')
            expect(page.locator('#reportBody [role=meter]')).to_have_attribute('aria-valuenow','16.875')
            expect(page.locator('#reportBody .impact-status')).to_contain_text('Mức ảnh hưởng chưa xác định')
            expect(page.locator('.report-finding')).to_contain_text('Có dấu hiệu giống vết dầu')
            expect(page.locator('.report-finding')).to_contain_text('3. Cần làm gì tiếp theo?')
            page.locator('.evidence-link').click()
            expect(page.locator('#findingDialog')).to_be_visible()
            expect(page.locator('#detailAssessment')).to_contain_text('Có dấu hiệu giống vết dầu')
            page.locator('#detailAssessment .technical-details summary').click()
            expect(page.locator('#detailAssessment')).to_contain_text('không phải mức độ nguy hiểm')
            page.locator('#closeFinding').click()
            page.emulate_media(media='print')
            expect(page.locator('.report-finding')).to_be_visible()
            expect(page.locator('.evidence-link')).to_be_hidden()
            page.emulate_media(media='screen')
            for ext, button in [('json', '#downloadJSON'), ('csv', '#downloadCSV')]:
                with page.expect_download() as event:
                    page.locator(button).click()
                event.value.save_as(str(OUT / ('scan-report.' + ext)))
            exported = json.loads((OUT / 'scan-report.json').read_text())
            assert exported['id'] == 'scan-new' and exported['source'] == 'manual_face'
            assert 'dầu' in exported['assessments'][0]['meaning']
            assert exported['assessments'][0]['action']
            assert exported['assessments'][0]['finding_number'] == 1
            rows = list(csv.reader(io.StringIO((OUT / 'scan-report.csv').read_text(encoding='utf-8-sig'))))
            assert rows[1][1] == "'=fixture.png", rows
            page.locator('#reportSelect').select_option('older-clean')
            expect(page.locator('#reportBody')).to_contain_text('older-clean')
            expect(page.locator('#reportBody')).to_contain_text('không chứng minh hầm sạch')
            page.locator('#reportSelect').select_option('')
            expect(page.locator('#downloadCSV')).to_be_disabled()
            page.locator('[data-tab=history]').click()
            page.locator('#historyRows tr').last.get_by_role('button', name='Xem phát hiện', exact=True).click()
            expect(page.locator('#currentFace')).to_have_text('Vách sau')
            expect(page.locator('#findingCount')).to_have_text('0')
            passed('guide/history/report switching, zero findings, CSV formula escaping and JSON exports')
            page.set_viewport_size({'width': 390, 'height': 844})
            screenshot('04-mobile-workspace')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'workspace horizontal overflow at 390px'
            for tab in ['guide', 'history', 'reports', 'home']:
                page.locator('[data-tab=' + tab + ']').click()
                expect(page.locator('#tab-' + tab)).to_be_visible()
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), tab + ' horizontal overflow at 390px'
            page.locator('#openModel').click()
            expect(page.locator('#modelDialog')).to_be_visible()
            assert page.locator('#modelDialog').evaluate('(e)=>e.scrollWidth<=e.clientWidth'), 'model dialog overflow'
            page.locator('#closeModel').click()
            page.locator('[data-tab=history]').click()
            page.locator('#historyRows tr').first.get_by_role('button', name='Xem phát hiện', exact=True).click()
            page.locator('.finding-item').click()
            expect(page.frame_locator('#detailViewer').locator('#notice')).to_contain_text('Vách trái')
            assert page.locator('#findingDialog').evaluate('(e)=>e.scrollWidth<=e.clientWidth'), 'finding dialog overflow'
            assert page.frame_locator('#detailViewer').locator('body').evaluate('()=>document.documentElement.scrollHeight<=innerHeight'), 'compact viewer scroll overflow'
            screenshot('06-mobile-finding')
            page.locator('#closeFinding').click()
            passed('390px responsive tabs, model and 3D finding dialogs without overflow')
            page.locator('#logout').click()
            expect(page.locator('#landing')).to_be_visible()
            expect(page.locator('#holdViewer')).not_to_have_attribute('src', '/hold3d/?embedded=1')
            screenshot('05-mobile-landing')
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), 'landing horizontal overflow at 390px'
            login()
            auth['expire'] = True
            page.locator('[data-tab=history]').click()
            expect(page.locator('#landing')).to_be_visible()
            expect(page.locator('#workspace')).to_be_hidden()
            passed('logout cleanup and expired-session 401 returns to landing')
            assert not errors, errors
            passed('no uncaught browser JavaScript errors')
        except Exception as exc:
            screenshot('FAILURE')
            results.append('FAIL: ' + str(exc))
            raise
        finally:
            (OUT / 'results.json').write_text(json.dumps({'mode': 'REAL HEADLESS CHROMIUM + MOCK API; not real backend/model E2E', 'results': results, 'page_errors': errors, 'requests': requests}, ensure_ascii=False, indent=2))
            browser.close()
    print('Artifacts:', OUT)

if __name__ == '__main__':
    main()
