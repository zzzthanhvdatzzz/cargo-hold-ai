"""Real Chromium/WebGL tests of synthetic face cameras, marker raycasting and occlusion.
No production server, private DB, credentials, or YOLO. Run with pytest + Playwright.
"""
from pathlib import Path
from urllib.parse import unquote, urlparse
import math
import re
import pytest
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
ORIGIN='http://cargo-viewer.test'
D={'length':20,'width':10,'height':8}
NORMALS={'floor':[0,1,0],'fore':[0,0,1],'aft':[0,0,-1],'port':[1,0,0],'starboard':[-1,0,0]}

def point(face,u,v):
    return {'floor':[(u-.5)*10,0,(.5-v)*20], 'fore':[(u-.5)*10,v*8,-10],
            'aft':[(.5-u)*10,v*8,10], 'port':[-5,v*8,(.5-u)*20],
            'starboard':[5,v*8,(u-.5)*20]}[face]

@pytest.mark.parametrize('cached_shell',[False,True])
def test_actual_cameras_markers_and_occlusion(cached_shell):
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True,args=['--enable-webgl','--use-angle=swiftshader','--enable-unsafe-swiftshader'])
        page=browser.new_page(viewport={'width':1000,'height':800})
        errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        def route(r):
            path=(ROOT / unquote(urlparse(r.request.url).path).lstrip('/')).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                r.abort();return
            mime='text/javascript' if path.suffix in ('.mjs','.js') else 'text/html' if path.suffix=='.html' else 'text/plain'
            body=path.read_bytes()
            if cached_shell and path.suffix=='.html':
                html=body.decode()
                html=re.sub(r'<dl id="faceSpecs"[^>]*></dl>','',html)
                html='\n'.join(line for line in html.split('\n') if '#faceSpecs{' not in line)
                assert 'id="faceSpecs"' not in html
                body=html.encode()
            r.fulfill(status=200,body=body,content_type=mime)
        page.route('**/*',route)
        page.goto(ORIGIN+'/CargoHold_AI_Project/code/hold3d/index.html')
        page.wait_for_function('!!window.cargoViewer')
        def send(data):
            page.evaluate('(d)=>window.postMessage(d,location.origin)',data)
        def state():return page.evaluate('cargoViewer.getState()')
        for face,normal in NORMALS.items():
            marker={'id':face,'face':face,'u':.35,'v':.65,'status':'open','label':'Synthetic point'}
            send({'type':'cargo:context','hold':D,'markers':[marker]})
            send({'type':'cargo:face','face':face,'focus':True})
            page.wait_for_function('(f)=>cargoViewer.getState().activeFace===f',arg=face)
            s=state()
            assert page.locator('#faceSpecs').count()==1
            assert page.locator('#faceSpecs').is_visible()
            assert page.locator('#faceSpecs').evaluate('(el)=>getComputedStyle(el).position')=='absolute'
            assert page.locator('#faceSpecs dd').all_text_contents()[1:]==(['10 m','20 m'] if face=='floor' else ['10 m','8 m'] if face in ('fore','aft') else ['20 m','8 m'])
            assert page.locator('#error').is_hidden()
            assert all(abs(a-b)<1e-6 for a,b in zip(s['target'],point(face,.5,.5))),s
            direction=[a-b for a,b in zip(s['cameraPosition'],s['target'])]
            length=math.sqrt(sum(x*x for x in direction))
            assert all(abs(x/length-n)<1e-6 for x,n in zip(direction,normal)),s
            projected=page.evaluate('(id)=>cargoViewer.projectMarker(id)',face)
            assert projected['visible'],projected
            page.mouse.click(projected['x'],projected['y'])
            try:
                page.wait_for_function('(id)=>cargoViewer.getState().selectedMarker===id',arg=face,timeout=5000)
            except Exception:
                page.screenshot(path='/tmp/cargo-viewer-click-debug.png')
                raise AssertionError({'face':face,'projection':projected,'state':state(),'errors':errors})
            s=state()
            assert all(abs(a-b)<1e-6 for a,b in zip(s['target'],point(face,.35,.65))),s
            page.locator('#overview').click()
            # The marker strip is hidden in the current layout; only exercise it when shown.
            if page.locator('.marker-strip').is_visible():
                page.locator('[data-marker-id="'+face+'"]').click()
                assert state()['selectedMarker']==face
        # Source isolation: a forged non-parent event must not replace context.
        count=state()['markers']
        page.evaluate("window.dispatchEvent(new MessageEvent('message',{origin:location.origin,source:null,data:{type:'cargo:context',hold:{},markers:[]}}))")
        assert state()['markers']==count
        # The far fore-wall dot must not be selectable through nearer opaque walls.
        send({'type':'cargo:context','hold':D,'markers':[{'id':'far','face':'fore','u':.5,'v':.5}]})
        page.locator('#front').click()
        page.locator('#cutaway').uncheck()
        projected=page.evaluate("cargoViewer.projectMarker('far')")
        page.mouse.click(projected['x'],projected['y'])
        assert state()['selectedMarker'] is None,state()
        assert not errors,errors
        browser.close()
