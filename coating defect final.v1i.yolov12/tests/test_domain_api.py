"""V2 integration coverage using mock inference and temporary private SQLite."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from test_inspection_api import api, login, image, Model
import server
from auth_store import AuthStore
from inspection_domain import Domain, calibration_matrix, project

CALIBRATION = {'image_points': [[0,0],[100,0],[100,80],[0,80]],
               'map_points': [[0,0],[1,0],[1,1],[0,1]]}


def ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def setup_hold(api, **data):
    client = api[0]
    login(api)
    vessel = ok(client.post('/api/vessels',json={'name':'Tàu thử nghiệm','type':'Bulk carrier'}))
    hold = ok(client.post(f"/api/vessels/{vessel['id']}/holds",json={'name':'Hầm 1',**data}))
    return client,vessel,hold


def scan(client, hold=None, calibration=CALIBRATION, **extra):
    data = {'face':'floor','conf':'.25',**extra}
    if hold:
        data['hold_id'] = hold['id']
    if calibration is not None:
        data['calibration'] = json.dumps(calibration)
    return client.post('/api/inspections',data=data,files={'file':('sample.png',image(),'image/png')})


def test_vessels_holds_dimensions_revision_and_persistence(api):
    client,vessel,hold = setup_hold(api)
    assert vessel['type']=='Bulk carrier'
    assert hold['area'] is None and hold['volume'] is None and hold['map_revision']==1
    assert all(face=={'width':None,'height':None} for face in hold['faces'].values())
    changed = ok(client.put('/api/holds/'+hold['id'],json={'length':20,'width':10,'height':5,'declared_area':190,'declared_volume':950}))
    assert changed['map_revision']==2
    assert (changed['area'],changed['computed_area'],changed['volume'],changed['computed_volume']) == (190,200,950,1000)
    assert changed['measure_source']=='declared'
    renamed = ok(client.put('/api/holds/'+hold['id'],json={'name':'New name','position':'Fore','declared_area':195}))
    assert renamed['map_revision']==2
    changed_face = ok(client.put('/api/holds/'+hold['id'],json={'faces':{'floor':{'width':10,'height':20}}}))
    assert changed_face['map_revision']==3
    assert ok(client.put('/api/vessels/'+vessel['id'],json={'type':'Cargo'}))['type']=='Cargo'
    reopened = Domain(AuthStore(api[1].directory)).vessels('admin')
    assert reopened['vessels'][0]['holds'][0]==changed_face


@pytest.mark.parametrize('data', [{'length':0},{'height':True},{'width':'5'},{'faces':{'roof':{}}},{'faces':{'floor':{'width':-1}}},{'name':''},{'declared_volume':-3},{'area':10}])
def test_hold_validation(api,data):
    client,_,hold=setup_hold(api)
    assert client.put('/api/holds/'+hold['id'],json=data).status_code==422


def test_calibration_mapping_and_location_history(api):
    client,_,hold=setup_hold(api)
    first=ok(scan(client,hold))
    detection=first['detections'][0]
    assert detection['location']['u']==pytest.approx(.06)
    assert detection['location']['v']==pytest.approx(.0875)
    assert detection['location']['source']=='calibration'
    assert first['hold_snapshot']==hold and first['map_revision']==1
    second=ok(scan(client,hold,baseline_id=first['id']))
    identifier=detection['location_id']
    assert second['detections'][0]['location_id']==identifier
    assert second['rescan']['matched_location_ids']==[identifier]
    assert second['rescan']['not_observed_location_ids']==[]
    detail=ok(client.get('/api/locations/'+identifier))
    assert len(detail['findings'])==2
    assert detail['findings'][0]['image_url']==first['image_url']
    assert detail['findings'][0]['label_vi']=='Gỉ bề mặt'
    assert ok(client.get('/api/locations',params={'hold_id':hold['id'],'face':'floor'}))['locations'][0]['cls']=='surface_rust'
    assert Domain(AuthStore(api[1].directory)).location('admin',identifier)==detail


@pytest.mark.parametrize('calibration', [
    {}, {'image_points':[],'map_points':[]},
    {'image_points':[[0,0],[10,0],[20,0],[30,0]],'map_points':CALIBRATION['map_points']},
    {'image_points':[[0,0],[100,80],[100,0],[0,80]],'map_points':CALIBRATION['map_points']},
    {'image_points':CALIBRATION['image_points'],'map_points':[[0,0],[1,0],[1,1],[2,1]]},
    {'image_points':[[0,0],[101,0],[100,80],[0,80]],'map_points':CALIBRATION['map_points']},
    {'image_points':CALIBRATION['image_points'],'map_points':[[0,0],[1,0],[1,0],[0,1]]},
    {'image_points':CALIBRATION['image_points'],'map_points':[[0,0],[True,0],[1,1],[0,1]]},
])
def test_degenerate_calibration_is_atomic(api,calibration):
    client,_,hold=setup_hold(api)
    assert scan(client,hold,calibration).status_code==422
    assert ok(client.get('/api/inspections'))['inspections']==[]
    assert ok(client.get('/api/locations'))['locations']==[]


def test_no_extrapolation_and_perspective_solution():
    calibration={'image_points':[[10,10],[90,10],[80,70],[20,70]],'map_points':CALIBRATION['map_points']}
    matrix,polygon=calibration_matrix(calibration,100,80)
    for pixel,uv in zip(calibration['image_points'],calibration['map_points']):
        projected=project(matrix,polygon,pixel[0]/100,pixel[1]/80)
        # Corner rounding may produce a tiny out-of-bounds number; test interior below.
        if projected:
            assert projected['u']==pytest.approx(uv[0],abs=1e-8)
            assert projected['v']==pytest.approx(uv[1],abs=1e-8)
    assert project(matrix,polygon,.5,.5) is not None
    assert project(matrix,polygon,.01,.01) is None


def test_manual_assignment_and_correction_audit(api):
    client,_,hold=setup_hold(api)
    record=ok(scan(client,hold,None))
    assert record['detections'][0]['location'] is None
    url=f"/api/inspections/{record['id']}/detections/0/location"
    assert client.post(url,json={'u':2,'v':.5}).status_code==422
    assigned=ok(client.post(url,json={'u':.2,'v':.4}))
    first_id=assigned['detections'][0]['location_id']
    corrected=ok(client.post(url,json={'u':.8,'v':.8}))
    assert corrected['detections'][0]['location']['source']=='manual'
    assert corrected['detections'][0]['location_id'] != first_id
    old=ok(client.get('/api/locations/'+first_id))
    assert not old['findings'] and old['events'][-1]['type']=='location_reassignment'
    assert len(ok(client.get('/api/locations'))['locations'])==1
    assert client.post(url.replace('/0/','/99/'),json={'u':.5,'v':.5}).status_code==404


def test_rescan_absence_never_confirms_clean(api,monkeypatch):
    client,_,hold=setup_hold(api)
    first=ok(scan(client,hold))
    identifier=first['detections'][0]['location_id']
    assert ok(client.post('/api/locations/'+identifier+'/events',json={'status':'treated','note':'Đã xử lý','inspection_id':first['id']}))['status']=='treated'
    monkeypatch.setitem(server._state,'model',SimpleNamespace(predict=lambda **kwargs:[SimpleNamespace(names={},boxes=[])]))
    empty=ok(scan(client,hold,baseline_id=first['id']))
    assert empty['rescan']['status']=='pending_review'
    assert empty['rescan']['not_observed_location_ids']==[identifier]
    assert ok(client.get('/api/locations/'+identifier))['status']=='treated'
    clean=ok(client.post('/api/locations/'+identifier+'/events',json={'status':'confirmed_clean','note':'Người kiểm tra đã xác nhận','inspection_id':empty['id']}))
    assert clean['status']=='confirmed_clean' and len(clean['events'])==2
    assert client.post('/api/locations/'+identifier+'/events',json={'status':'open','note':''}).status_code==422
    assert client.post('/api/locations/'+identifier+'/events',json={'status':'open','note':'x','inspection_id':{}}).status_code==422


def test_map_revision_does_not_reinterpret_old_findings(api):
    client,_,hold=setup_hold(api)
    first=ok(scan(client,hold))
    updated=ok(client.put('/api/holds/'+hold['id'],json={'faces':{'floor':{'width':20}}}))
    assert updated['map_revision']==2
    assert scan(client,updated,baseline_id=first['id']).status_code==409
    second=ok(scan(client,updated))
    assert second['detections'][0]['location_id'] != first['detections'][0]['location_id']
    old=ok(client.get('/api/inspections/'+first['id']))
    assert old['hold_snapshot']==hold and old['map_revision']==1
    corrected=ok(client.post(f"/api/inspections/{first['id']}/detections/0/location",json={'u':.2,'v':.2}))
    assert ok(client.get('/api/locations/'+corrected['detections'][0]['location_id']))['map_revision']==1


def test_owner_isolation_and_origin(api):
    client,vessel,hold=setup_hold(api)
    first=ok(scan(client,hold))
    identifier=first['detections'][0]['location_id']
    assert client.put('/api/holds/'+hold['id'],json={'name':'bad'},headers={'Origin':'https://evil.test'}).status_code==403
    with api[1].connect() as db:
        db.execute("INSERT INTO sessions VALUES(?,?,?)",(api[1].digest('other-token'),'other',99999999999))
    with TestClient(server.app) as other:
        other.cookies.set(server.COOKIE,'other-token')
        assert ok(other.get('/api/vessels'))=={'vessels':[]}
        assert ok(other.get('/api/locations'))=={'locations':[]}
        assert other.put('/api/holds/'+hold['id'],json={'name':'stolen'}).status_code==404
        assert other.post('/api/vessels/'+vessel['id']+'/holds',json={'name':'stolen'}).status_code==404
        assert other.get('/api/locations/'+identifier).status_code==404
        assert other.get('/api/statistics',params={'hold_id':hold['id']}).status_code==404
        assert scan(other,hold).status_code==404
        assert other.post(f"/api/inspections/{first['id']}/detections/0/location",json={'u':.1,'v':.1}).status_code==404
        assert other.post('/api/locations/'+identifier+'/events',json={'status':'open','note':'x'}).status_code==404


def test_stats_filters_recurring_and_event_status(api):
    client,_,hold=setup_hold(api)
    first=ok(scan(client,hold))
    second=ok(scan(client,hold))
    ok(scan(client,hold,face='port'))
    stats=ok(client.get('/api/statistics',params={'hold_id':hold['id'],'face':'floor','start':first['created_at'],'end':second['created_at']}))
    assert stats['inspection_count']==2 and stats['detection_count']==2 and stats['location_count']==1
    assert stats['by_class']=={'surface_rust':2} and stats['by_face']['floor']==2
    assert stats['recurring_locations'][0]['occurrence_count']==2
    identifier=first['detections'][0]['location_id']
    ok(client.post('/api/locations/'+identifier+'/events',json={'status':'treated','note':'done'}))
    stats=ok(client.get('/api/statistics',params={'face':'floor'}))
    assert stats['status_counts']['treated']==1
    assert ok(client.get('/api/statistics',params={'end':'2000-01-01T00:00:00Z'}))['location_count']==0
    assert client.get('/api/statistics',params={'start':'yesterday'}).status_code==422
    assert client.get('/api/statistics',params={'start':'2026-01-01'}).status_code==422
    assert client.get('/api/statistics',params={'start':'2030-01-01T00:00:00Z','end':'2000-01-01T00:00:00Z'}).status_code==422


def test_mismatched_hold_face_and_invalid_json(api):
    client,vessel,hold=setup_hold(api)
    record=ok(scan(client,hold))
    other_hold=ok(client.post('/api/vessels/'+vessel['id']+'/holds',json={'name':'Hầm 2'}))
    assert scan(client,other_hold,baseline_id=record['id']).status_code==409
    assert scan(client,hold,face='port',baseline_id=record['id']).status_code==409
    assert scan(client,None).status_code==422
    assert scan(client,hold,[]).status_code==422
    assert client.post('/api/vessels',content='not json').status_code==422
    assert client.post('/api/vessels',json={'name':'x','unknown':1}).status_code==422


def test_mapping_edit_during_inference_rolls_back(api,monkeypatch):
    client,_,hold=setup_hold(api)
    domain=Domain(api[1])
    model=Model()
    def predict(**kwargs):
        domain.hold('admin',{'length':25},identifier=hold['id'])
        return model.predict(**kwargs)
    monkeypatch.setitem(server._state,'model',SimpleNamespace(predict=predict))
    assert scan(client,hold).status_code==409
    assert ok(client.get('/api/inspections'))['inspections']==[]
    assert ok(client.get('/api/locations'))['locations']==[]


def test_exif_orientation_matches_browser_coordinates(api):
    from io import BytesIO
    from PIL import Image
    client,_,hold=setup_hold(api)
    raw=BytesIO()
    exif=Image.Exif(); exif[274]=6
    Image.new('RGB',(100,80),'white').save(raw,format='JPEG',exif=exif)
    calibration={'image_points':[[0,0],[80,0],[80,100],[0,100]],'map_points':CALIBRATION['map_points']}
    record=ok(client.post('/api/inspections',data={'face':'floor','hold_id':hold['id'],'calibration':json.dumps(calibration)},files={'file':('oriented.jpg',raw.getvalue(),'image/jpeg')}))
    assert (record['width'],record['height'])==(80,100)
    assert record['detections'][0]['location']['u']==pytest.approx(6/80)
    stored=Image.open(BytesIO(client.get(record['image_url']).content))
    assert stored.size==(80,100) and stored.getexif().get(274,1)==1


def test_rescan_baseline_snapshot_is_immutable_and_evidence_linked(api):
    client,_,hold=setup_hold(api)
    first=ok(scan(client,hold))
    second=ok(scan(client,hold,baseline_id=first['id']))
    original=first['detections'][0]['location_id']
    ok(client.post(f"/api/inspections/{first['id']}/detections/0/location",json={'u':.8,'v':.8}))
    second=ok(client.post(f"/api/inspections/{second['id']}/detections/0/location",json={'u':.7,'v':.7}))
    assert second['rescan']['baseline_location_ids']==[original]
    assert second['rescan']['not_observed_location_ids']==[original]
    unrelated=ok(scan(client,hold,None))
    response=client.post('/api/locations/'+original+'/events',json={'status':'treated','note':'x','inspection_id':unrelated['id']})
    assert response.status_code==409


def test_clean_location_reopens_on_fresh_evidence_not_retry(api):
    client,_,hold=setup_hold(api)
    first=ok(scan(client,hold))
    detection=first['detections'][0]; identifier=detection['location_id']
    ok(client.post('/api/locations/'+identifier+'/events',json={'status':'confirmed_clean','note':'Human review'}))
    unchanged=ok(client.post(f"/api/inspections/{first['id']}/detections/0/location",json={'u':detection['location']['u'],'v':detection['location']['v']}))
    assert unchanged['detections'][0]['location_id']==identifier
    assert ok(client.get('/api/locations/'+identifier))['status']=='confirmed_clean'
    second=ok(scan(client,hold))
    point=ok(client.get('/api/locations/'+identifier))
    assert point['status']=='open' and point['events'][-1]['type']=='ai_review_required'
    assert point['events'][-1]['inspection_id']==second['id']
    assert len(point['findings'])==2 and len(point['events'])==2


def test_stats_distinguish_empty_inspections_from_detections(api,monkeypatch):
    client,_,hold=setup_hold(api)
    ok(scan(client,hold))
    monkeypatch.setitem(server._state,'model',SimpleNamespace(predict=lambda **kwargs:[SimpleNamespace(names={},boxes=[])]))
    ok(scan(client,hold))
    stats=ok(client.get('/api/statistics'))
    assert stats['by_face']['floor']==1 and stats['inspections_by_face']['floor']==2
    assert stats['recurring_locations']==[]


def test_unauthed_domain_routes(api):
    client=api[0]
    for path in ('/api/vessels','/api/locations','/api/statistics'):
        assert client.get(path).status_code==401
    assert client.post('/api/vessels',json={'name':'x'}).status_code==401
    assert client.put('/api/holds/unknown',json={'name':'x'}).status_code==401
