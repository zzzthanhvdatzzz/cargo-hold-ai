"""Chromium + real FastAPI + temporary SQLite; only YOLO inference is mocked.
No TCP server, no production credentials/data: route browser requests to TestClient.
Requires playwright, FastAPI, pillow, httpx and python-multipart.
"""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from playwright.sync_api import sync_playwright, expect
from test_inspection_api import Model, image
import server
from auth_store import AuthStore


def main():
    with tempfile.TemporaryDirectory(prefix='cargo-e2e-') as directory:
        server._store = AuthStore(Path(directory) / 'private')
        password = (server._store.directory / 'ADMIN_LOGIN.txt').read_text().splitlines()[1][10:]
        server._state = {'model': Model(), 'path': 'test-only.pt', 'error': ''}
        origin = 'http://cargo-e2e.test'
        with TestClient(server.app, base_url=origin) as api, sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True, args=['--enable-webgl', '--use-angle=swiftshader', '--enable-unsafe-swiftshader'])
            context = browser.new_context(viewport={'width': 1440, 'height': 1000})
            errors = []
            def route_request(route):
                request = route.request
                # Authenticate solely with the browser cookie, not TestClient's jar.
                api.cookies.clear()
                response = api.request(request.method, request.url,
                    headers=request.all_headers(), content=request.post_data_buffer)
                route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)
            context.route(origin + '/**', route_request)
            page = context.new_page()
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.goto(origin)
            expect(page.locator('#landing')).to_be_visible()
            page.locator('#openLogin').click()
            page.locator('[name=password]').fill(password)
            page.locator('#loginSubmit').click()
            expect(page.locator('#workspace')).to_be_visible()
            expect(page.locator('#modelStatus')).to_contain_text('test-only.pt')
            expect(page.frame_locator('#holdViewer').locator('#notice')).to_contain_text('Đáy hầm', timeout=20000)
            page.locator('[data-face=starboard]').click()
            page.locator('#scanFile').set_input_files({'name':'fixture.png','mimeType':'image/png','buffer':image()})
            page.locator('#scanButton').click()
            expect(page.locator('#scanStatus')).to_contain_text('Đã lưu hồ sơ')
            expect(page.locator('#findingCount')).to_have_text('1')
            page.locator('.finding-item').click()
            expect(page.locator('#detailTitle')).to_have_text('Gỉ bề mặt')
            page.wait_for_function('document.querySelector("#evidenceCanvas").width === 100')
            expect(page.locator('#evidenceError')).to_be_hidden()
            page.locator('#closeFinding').click()
            page.reload()
            expect(page.locator('#workspace')).to_be_visible()
            page.locator('[data-tab=history]').click()
            expect(page.locator('#historyRows tr')).to_have_count(1)
            page.locator('#historyRows').get_by_role('button',name='Báo cáo',exact=True).click()
            expect(page.locator('#reportBody')).to_contain_text('Vách phải')
            expect(page.locator('#reportBody')).to_contain_text('test-only.pt')
            stored = server._store.history('admin')
            assert len(stored) == 1 and stored[0]['face'] == 'starboard'
            assert stored[0]['model'] == 'test-only.pt'
            assert context.cookies()[0]['httpOnly']
            page.locator('#logout').click()
            expect(page.locator('#landing')).to_be_visible()
            status = page.evaluate('async()=> (await fetch("/api/inspections")).status')
            assert status == 401
            assert not errors, errors
            browser.close()
            print('PASS: Chromium + real API login/cookie, face scan, saved JPEG evidence, reload/session, persisted history/report, logout protection; YOLO mocked only.')


if __name__ == '__main__':
    main()
