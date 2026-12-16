"""Cleanliness rules, mask handling, model registry, roles, m2 projection and DB migration."""
import json
import sqlite3
import sys
from types import SimpleNamespace

import pytest
from PIL import Image

from test_inspection_api import api, login, image, Scalar
import server
import cleanliness
from auth_store import AuthStore

CALIBRATION = {'image_points': [[0, 0], [100, 0], [100, 80], [0, 80]],
               'map_points': [[0, 0], [1, 0], [1, 1], [0, 1]]}
CURRENT_CLASSES = ['surface_rust', 'paint_peeling', 'paint_flaking', 'paint_blistering', 'paint_crack',
                   'paint_sagging', 'paint_orange_peel', 'paint_scratches', 'paint_damage', 'wet_area_water',
                   'water_marks', 'oil_marks', 'paint_pinholes', 'paint_solvent_pop', 'paint_dust_nibs', 'paint_fisheye']


def ok(response):
    assert response.status_code == 200, response.text
    return response.json()


class MaskModel:
    """Fake segmentation model: one oil mark polygon covering the top-left quarter of a 100x80 image."""
    names = {0: 'oil_marks', 1: 'paint_orange_peel'}

    def __init__(self, polygons=None, classes=(0,)):
        self.polygons = polygons or [[[0, 0], [50, 0], [50, 40], [0, 40]]]
        self.classes = classes
        self.calls = []

    def predict(self, source, conf, verbose, **kwargs):
        self.calls.append(source.size)
        boxes, xy = [], []
        for cls, poly in zip(self.classes, self.polygons):
            xs, ys = [p[0] for p in poly], [p[1] for p in poly]
            boxes.append(SimpleNamespace(cls=[Scalar(cls)], conf=[Scalar(.8)],
                                         xyxy=[Scalar([min(xs), min(ys), max(xs), max(ys)])]))
            xy.append(poly)
        return [SimpleNamespace(names=self.names, boxes=boxes, masks=SimpleNamespace(xy=xy))]


def det(cls, box, polygon=None):
    d = {'cls': cls, 'conf': .9, 'box': box}
    if polygon:
        d['polygon'] = polygon
    return cleanliness.annotate(d, 100, 100)


# ------------------------------------------------------------------ rules

def test_model_class_check_rejects_generic_weights():
    assert cleanliness.check_model_classes(CURRENT_CLASSES)['ok']
    coco = cleanliness.check_model_classes(['person', 'bicycle', 'car', 'bird'])
    assert not coco['ok'] and 'không thuộc' in coco['message']
    assert not cleanliness.check_model_classes([])['ok']
    legacy = ['Bubble', 'Complex_crack', 'Orange_peel', 'Peel_off', 'rust', 'Stain']
    assert cleanliness.check_model_classes(legacy)['ok']


def test_verdicts_follow_grain_clean_rules():
    assert cleanliness.assess([det('oil_marks', [0, 0, 10, 10])], 100, 100)['verdict'] == 'fail'
    assert cleanliness.assess([det('wet_area_water', [0, 0, 10, 10])], 100, 100)['verdict'] == 'fail'
    assert cleanliness.assess([det('paint_flaking', [0, 0, 10, 10])], 100, 100)['verdict'] == 'fail'
    rust = cleanliness.assess([det('surface_rust', [0, 0, 10, 10])], 100, 100)
    assert rust['verdict'] == 'attention' and rust['rust_pct'] == pytest.approx(1, abs=.2)
    cosmetic = cleanliness.assess([det('paint_orange_peel', [0, 0, 50, 50])], 100, 100)
    assert cosmetic['verdict'] == 'pass' and cosmetic['groups']['cosmetic']['count'] == 1
    assert cleanliness.assess([], 100, 100)['verdict'] == 'pass'
    tiny = det('oil_marks', [0, 0, 1, 1])  # 0.01 % of the image
    assert tiny['counted'] is False and cleanliness.assess([tiny], 100, 100)['verdict'] == 'pass'


def test_mask_area_is_used_instead_of_box():
    triangle = det('oil_marks', [0, 0, 40, 40], polygon=[[0, 0], [40, 0], [0, 40]])
    assert triangle['area_source'] == 'mask' and triangle['areaPct'] == pytest.approx(8)
    assert det('oil_marks', [0, 0, 40, 40])['areaPct'] == pytest.approx(16)
    a = cleanliness.assess([triangle], 100, 100)
    assert a['dirty_coverage_pct'] == pytest.approx(8, abs=.3)


def test_rust_grade_and_coating_condition_scales():
    assert [cleanliness.rust_grade(v) for v in (0, .05, .3, 1, 5, 30)] == ['Ri 0', 'Ri 1', 'Ri 2', 'Ri 3', 'Ri 4', 'Ri 5']
    assert [cleanliness.coating_condition(v) for v in (1, 5, 25)] == ['GOOD', 'FAIR', 'POOR']


def test_clip_and_projected_areas():
    clipped = cleanliness.clip_convex([[-1, -1], [2, -1], [2, 2], [-1, 2]], [[0, 0], [1, 0], [1, 1], [0, 1]])
    assert cleanliness.polygon_area(clipped) == pytest.approx(1)
    d = {'group': 'contamination', 'counted': True, 'uv_polygon': [[0, 0], [.5, 0], [.5, .5], [0, .5]]}
    areas = cleanliness.projected_areas([d], [[0, 0], [1, 0], [1, 1], [0, 1]], 10, 20)
    assert areas['inspected_area_m2'] == pytest.approx(200)
    assert areas['groups']['contamination'] == pytest.approx(50, rel=.02)
    assert areas['dirty_share_of_inspected_pct'] == pytest.approx(25, rel=.02)
    assert cleanliness.face_dimensions({'width': 10, 'length': 20, 'height': 8, 'faces': {}}, 'floor') == (10, 20)
    assert cleanliness.face_dimensions({'width': 10, 'length': 20, 'height': 8, 'faces': {'port': {'width': 15, 'height': None}}}, 'port') == (15, 8)


# ------------------------------------------------------------------ server

def test_inference_returns_mask_polygon_and_assessment(api, monkeypatch):
    client = api[0]
    monkeypatch.setitem(server._state, 'model', MaskModel())
    login(api)
    record = ok(client.post('/api/inspections', files={'file': ('a.png', image(), 'image/png')}, data={'face': 'floor'}))
    d = record['detections'][0]
    assert d['area_source'] == 'mask' and len(d['polygon']) >= 3 and d['group'] == 'contamination'
    assert d['areaPct'] == pytest.approx(25)
    assert record['assessment']['verdict'] == 'fail' and 'Grain clean' in record['conclusion']


def test_large_images_are_tiled_and_merged(monkeypatch):
    model = MaskModel(polygons=[[[10, 10], [60, 10], [60, 60], [10, 60]]])
    monkeypatch.setitem(server._config, 'tiling', 'auto')
    big = Image.new('RGB', (2600, 1000), 'white')
    found, tiles = server.run_model(model, big, .25)
    assert tiles > 1 and len(model.calls) == tiles + 1
    # The same object seen in the full image and the first tile is merged by NMS.
    assert len([f for f in found if f['box'][0] == 10]) == 1
    monkeypatch.setitem(server._config, 'tiling', 'off')
    model.calls.clear()
    assert server.run_model(model, big, .25)[1] == 0 and len(model.calls) == 1


def test_square_metres_from_calibrated_mask(api, monkeypatch):
    client = api[0]
    login(api)
    monkeypatch.setitem(server._state, 'model', MaskModel())
    vessel = ok(client.post('/api/vessels', json={'name': 'Tàu'}))
    hold = ok(client.post(f"/api/vessels/{vessel['id']}/holds", json={'name': 'Hầm 1', 'length': 20, 'width': 10, 'height': 8}))
    record = ok(client.post('/api/inspections', files={'file': ('a.png', image(), 'image/png')},
                            data={'face': 'floor', 'hold_id': hold['id'], 'calibration': json.dumps(CALIBRATION)}))
    area = record['assessment']['area_m2']
    assert area['face_area_m2'] == pytest.approx(200) and area['inspected_area_m2'] == pytest.approx(200)
    assert area['groups']['contamination'] == pytest.approx(50, rel=.03)
    assert record['detections'][0]['uv_polygon'] and record['detections'][0]['location_id']
    stats = ok(client.get('/api/statistics?hold_id=' + hold['id']))
    assert stats['verdicts']['fail'] == 1 and stats['by_group']['contamination'] == 1


def test_find_model_never_falls_back_to_coco(monkeypatch, tmp_path):
    registry = tmp_path / 'models.json'
    registry.write_text(json.dumps({'default': 'missing.pt', 'models': []}))
    monkeypatch.setattr(server, 'MODEL_REGISTRY', registry)
    assert server.find_model() is None  # yolo12n.pt exists next to server.py but is not used
    monkeypatch.setattr(server, 'MODEL_REGISTRY', tmp_path / 'absent.json')
    assert server.find_model() is None


def test_load_model_rejects_wrong_task(monkeypatch, tmp_path):
    fake = SimpleNamespace(names={0: 'person', 1: 'car'})
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=lambda _: fake))
    server.load_model(tmp_path / 'coco.pt')
    assert server._state['model'] is None and 'không thuộc' in server._state['error']
    good = SimpleNamespace(names=dict(enumerate(CURRENT_CLASSES)))
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=lambda _: good))
    server.load_model(tmp_path / 'good.pt')
    assert server._state['model'] is good
    server._state.update(model=None, path='', error='')


def test_model_switch_requires_registry_and_admin(api):
    client, store, _ = api
    login(api)
    assert client.post('/api/model', data={'name': 'yolo12n.pt'}).status_code == 400
    names = [m['name'] for m in ok(client.get('/api/models'))['models']]
    assert all('epoch' not in n and n != 'yolo12n.pt' for n in names)
    store.add_user('inspector1')
    password = (store.directory / 'LOGIN_inspector1.txt').read_text().splitlines()[1][10:]
    client.post('/api/logout')
    assert ok(client.post('/api/login', json={'username': 'inspector1', 'password': password}))
    assert ok(client.get('/api/session'))['user']['role'] == 'inspector'
    if names:
        assert client.post('/api/model', data={'name': names[0]}).status_code == 403
    assert store.role('admin') == 'admin'


def test_password_change_removes_bootstrap_file(api):
    client, store, password = api
    login(api)
    assert (store.directory / 'ADMIN_LOGIN.txt').exists()
    ok(client.post('/api/password', json={'current_password': password, 'new_password': 'a-new-password'}))
    assert not (store.directory / 'ADMIN_LOGIN.txt').exists()


def test_old_database_is_migrated(tmp_path):
    directory = tmp_path / 'private'
    directory.mkdir()
    db = sqlite3.connect(directory / 'cargo.sqlite3')
    db.executescript('''
        CREATE TABLE users(username TEXT PRIMARY KEY, salt TEXT NOT NULL, password_hash TEXT NOT NULL);
        CREATE TABLE inspections(id TEXT PRIMARY KEY, username TEXT NOT NULL, record TEXT NOT NULL, image BLOB NOT NULL);
    ''')
    db.execute("INSERT INTO users VALUES('admin','00','00')")
    db.execute('INSERT INTO inspections VALUES(?,?,?,?)',
               ('a' * 32, 'admin', json.dumps({'id': 'a' * 32, 'hold_id': 'h1', 'face': 'fore', 'created_at': '2026-11-01T00:00:00+00:00'}), b''))
    db.commit(); db.close()
    store = AuthStore(directory)
    assert store.role('admin') == 'admin'
    with store.connect() as conn:
        assert conn.execute('SELECT hold_id, face FROM inspections').fetchone() == ('h1', 'fore')
