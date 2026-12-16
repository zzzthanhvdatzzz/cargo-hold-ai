"""Offline API tests: mock model, isolated credentials/database, no YOLO."""
from io import BytesIO
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
from auth_store import AuthStore


class Scalar:
    def __init__(self, value): self.value = value
    def item(self): return self.value
    def tolist(self): return self.value


class Model:
    names = {0: 'surface_rust'}
    def predict(self, source, conf, verbose):
        return [SimpleNamespace(names=self.names, boxes=[SimpleNamespace(
            cls=[Scalar(0)], conf=[Scalar(.9)], xyxy=[Scalar([1, 2, 11, 12])])])]


@pytest.fixture
def api(tmp_path, monkeypatch):
    store = AuthStore(tmp_path / 'private')
    monkeypatch.setattr(server, '_store', store)
    monkeypatch.setattr(server, '_state', {'model': Model(), 'path': 'mock.pt', 'error': ''})
    with TestClient(server.app) as client:
        password = (store.directory / 'ADMIN_LOGIN.txt').read_text().splitlines()[1][10:]
        yield client, store, password


def login(api):
    client, _, password = api
    response = client.post('/api/login', json={'username': 'admin', 'password': password})
    assert response.status_code == 200
    return response


def image():
    stream = BytesIO()
    Image.new('RGB', (100, 80), 'white').save(stream, format='PNG')
    return stream.getvalue()


def post_image(client, **data):
    return client.post('/api/inspections', files={'file': ('../sample.png', image(), 'image/png')}, data={'face': 'floor', 'conf': '.25', **data})


def test_unauthenticated(api):
    client, _, _ = api
    for route in ['/api/session', '/api/models', '/api/inspections', '/api/inspections/' + 'a'*32 + '/image']:
        assert client.get(route).status_code == 401
    for route in ['/api/model', '/api/predict', '/api/inspections', '/api/logout']:
        assert client.post(route).status_code == 401
    assert client.get('/api/health').status_code == 200


def test_login_logout_security(api):
    client, store, password = api
    assert client.post('/api/login', json={'username': 'admin', 'password': 'wrong'}).status_code == 401
    response = login(api)
    cookie = response.headers['set-cookie'].lower()
    assert 'httponly' in cookie and 'samesite=strict' in cookie
    token = client.cookies.get(server.COOKIE)
    with store.connect() as db:
        assert db.execute('SELECT token_hash FROM sessions').fetchone()[0] != token
        assert db.execute('SELECT password_hash FROM users').fetchone()[0] != password
    assert client.get('/api/session').json() == {'user': {'username': 'admin', 'role': 'admin'}}
    assert client.post('/api/logout').status_code == 200
    assert store.session(token) is None
    assert client.get('/api/session').status_code == 401
    assert (store.directory / 'ADMIN_LOGIN.txt').stat().st_mode & 0o777 == 0o600


def test_origin_and_rate_limit(api):
    client, _, password = api
    credentials = {'username': 'admin', 'password': password}
    assert client.post('/api/login', json=credentials, headers={'Origin': 'https://evil.example'}).status_code == 403
    assert client.post('/api/login', json=credentials, headers={'Origin': 'null'}).status_code == 403
    assert client.post('/api/login', json=credentials, headers={'Origin': 'http://testserver'}).status_code == 200
    assert client.post('/api/logout', headers={'Origin': 'https://evil.example'}).status_code == 403
    for _ in range(9):
        assert client.post('/api/login', json={'username': 'bad', 'password': 'bad'}).status_code == 401
    assert client.post('/api/login', json=credentials).status_code == 429


def test_persisted_history_and_image(api):
    client, store, _ = api
    login(api)
    response = post_image(client)
    assert response.status_code == 200, response.text
    record = response.json()
    assert record['source'] == 'manual_face' and record['filename'] == 'sample.png'
    assert record['count'] == 1 and record['detections'][0]['id'] == 0
    assert record['detections'][0]['label_vi'] == 'Gỉ bề mặt'
    assert 'AI hỗ trợ' in record['conclusion'] and 'không phải chứng nhận' in record['conclusion']
    assert client.get('/api/inspections/' + record['id']).json() == record
    history = client.get('/api/inspections').json()['inspections']
    assert history[0]['id'] == record['id'] and 'detections' not in history[0]
    pic = client.get(record['image_url'])
    assert pic.status_code == 200 and pic.headers['content-type'] == 'image/jpeg'
    assert pic.headers['cache-control'] == 'no-store'
    reopened = AuthStore(store.directory)
    assert reopened.get('admin', record['id'])[0] == record
    assert reopened.get('another-user', record['id']) is None


@pytest.mark.parametrize('data', [{'face':'roof'}, {'conf':'NaN'}, {'conf':'inf'}, {'conf':'-1'}, {'conf':'2'}])
def test_invalid_fields(api, data):
    login(api)
    assert post_image(api[0], **data).status_code == 422
    assert api[0].get('/api/inspections').json() == {'inspections': []}


def test_bad_image_missing_model_and_traversal(api, monkeypatch):
    client, _, _ = api
    login(api)
    assert client.post('/api/inspections', files={'file': ('x', b'not image')}, data={'face':'floor'}).status_code == 400
    assert client.post('/api/model', data={'name':'../outside.pt'}).status_code == 400
    assert client.post('/api/model', data={'name':'server.py'}).status_code == 400
    assert client.get('/api/inspections/not-an-id').status_code == 404
    monkeypatch.setitem(server._state, 'model', None)
    assert post_image(client).status_code == 503
    assert client.get('/api/inspections').json() == {'inspections': []}


def test_upload_and_image_bounds(api, monkeypatch):
    client, _, _ = api
    login(api)
    monkeypatch.setattr(server, 'MAX_UPLOAD', 10)
    assert post_image(client).status_code == 413
    monkeypatch.setattr(server, 'MAX_UPLOAD', 20*1024*1024)
    monkeypatch.setattr(server, 'MAX_PIXELS', 10)
    assert post_image(client).status_code == 400


def test_session_expiry(api):
    client, store, _ = api
    login(api)
    with store.connect() as db:
        db.execute('UPDATE sessions SET expires=0')
    assert client.get('/api/session').status_code == 401


def test_model_load_failure_clears_previous(api, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=lambda _: (_ for _ in ()).throw(ValueError('bad weights'))))
    server.load_model(tmp_path / 'bad.pt')
    assert server._state['model'] is None and server._state['path'] == ''


def test_bootstrap_idempotent_and_orphan_recovery(tmp_path):
    store = AuthStore(tmp_path / 'private')
    credential = store.directory / 'ADMIN_LOGIN.txt'
    original = credential.read_text()
    AuthStore(store.directory)
    assert credential.read_text() == original
    with store.connect() as db:
        db.execute('DELETE FROM users')
    recovered = AuthStore(store.directory)
    assert recovered.login('admin', original.splitlines()[1][10:])
