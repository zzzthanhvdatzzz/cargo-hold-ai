"""Tests for importing .blend / .glb 3D ship models into hold3d/assets/ships."""
import json
import struct
from pathlib import Path

import pytest

from test_inspection_api import api, login
import inspection_domain
import ship_importer


def _minimal_glb() -> bytes:
    # Single triangle mesh at [0..10, 0..5, -2..2]
    positions = struct.pack('<9f', 0.0, 0.0, -2.0, 10.0, 0.0, 2.0, 5.0, 5.0, 0.0)
    gltf = {
        'asset': {'version': '2.0'},
        'buffers': [{'byteLength': len(positions)}],
        'bufferViews': [{'buffer': 0, 'byteOffset': 0, 'byteLength': len(positions)}],
        'accessors': [{
            'bufferView': 0, 'componentType': 5126, 'count': 3, 'type': 'VEC3',
            'min': [0.0, 0.0, -2.0], 'max': [10.0, 5.0, 2.0],
        }],
        'meshes': [{'primitives': [{'attributes': {'POSITION': 0}}]}],
        'nodes': [{'name': 'Hold_01_floor', 'mesh': 0}],
        'scenes': [{'nodes': [0]}],
        'scene': 0,
    }
    j_bytes = json.dumps(gltf).encode('utf-8')
    j_pad = (4 - len(j_bytes) % 4) % 4
    j_bytes += b' ' * j_pad
    b_pad = (4 - len(positions) % 4) % 4
    b_bytes = positions + b'\x00' * b_pad
    total = 12 + 8 + len(j_bytes) + 8 + len(b_bytes)
    return (
        b'glTF'
        + struct.pack('<II', 2, total)
        + struct.pack('<II', len(j_bytes), 0x4E4F534A) + j_bytes
        + struct.pack('<II', len(b_bytes), 0x004E4942) + b_bytes
    )


def test_import_glb_and_permissions(api, tmp_path, monkeypatch):
    client, store, _ = api
    ships = tmp_path / 'ships'
    monkeypatch.setattr(inspection_domain, 'SHIPS_DIR', ships)
    login(api)

    # Reject unsupported extension and bad GLB
    r = client.post('/api/ship-models', files={'file': ('ship.obj', b'v 0 0 0', 'text/plain')})
    assert r.status_code == 422
    r = client.post('/api/ship-models', files={'file': ('bad.glb', b'not-a-glb', 'model/gltf-binary')})
    assert r.status_code == 422

    # Valid GLB upload creates model.glb + manifest.json and updates ship-models list
    r = client.post('/api/ship-models',
                    files={'file': ('My_Ship.glb', _minimal_glb(), 'model/gltf-binary')},
                    data={'name': 'Tàu Thử Nghiệm', 'vessel_type': 'Bulk Carrier'})
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload['ok'] is True
    model = payload['model']
    assert model['id'] == 'tau_thu_nghiem'
    assert model['hold_count'] == 1
    assert model['holds'][0]['node_name'] == 'Hold_01'
    assert (ships / 'tau_thu_nghiem/model.glb').is_file()
    assert (ships / 'tau_thu_nghiem/manifest.json').is_file()

    # Non-admin inspector cannot upload
    store.add_user('inspector1')
    pw = (store.directory / 'LOGIN_inspector1.txt').read_text().splitlines()[1][10:]
    client.post('/api/logout')
    assert client.post('/api/login', json={'username': 'inspector1', 'password': pw}).status_code == 200
    r = client.post('/api/ship-models', files={'file': ('x.glb', _minimal_glb(), 'model/gltf-binary')})
    assert r.status_code == 403


def test_import_real_blender_file(api, tmp_path, monkeypatch):
    blend = Path(__file__).resolve().parents[2] / 'models/handysize_31785dwt_ship.blend'
    if not blend.is_file() or not ship_importer.find_blender():
        pytest.skip('Blender or sample .blend not available')
    client = api[0]
    ships = tmp_path / 'ships'
    monkeypatch.setattr(inspection_domain, 'SHIPS_DIR', ships)
    login(api)

    r = client.post('/api/ship-models',
                    files={'file': (blend.name, blend.read_bytes(), 'application/octet-stream')},
                    data={'name': 'Handysize Blend Test', 'vessel_type': 'Handysize'})
    assert r.status_code == 200, r.text
    model = r.json()['model']
    assert model['id'] == 'handysize_blend_test'
    assert model['hold_count'] == 5
    assert (ships / 'handysize_blend_test/model.glb').stat().st_size > 10000


def test_generate_ship_from_json_spec_and_validate_package(api, tmp_path, monkeypatch):
    if not ship_importer.find_blender():
        pytest.skip('Blender not available')
    import importlib.util
    val_path = Path(__file__).resolve().parents[1] / 'CargoHold_AI_Project/code/ship_tools/validate_ship_package.py'
    spec_mod = importlib.util.spec_from_file_location('validate_ship_package', val_path)
    validator = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(validator)

    client = api[0]
    ships = tmp_path / 'ships'
    monkeypatch.setattr(inspection_domain, 'SHIPS_DIR', ships)
    login(api)

    coaster_spec = {
        'name': 'Tàu Coaster 6.500 DWT (3 hầm, 2 cẩu)',
        'vessel_type': 'Tàu hàng rời Coaster',
        'dwt': 6500,
        'loa_m': 105.0,
        'beam_m': 16.0,
        'depth_m': 9.2,
        'draft_m': 6.4,
        'hold_count': 3,
        'crane_count': 2,
    }
    r = client.post('/api/ship-models', data={'spec_json': json.dumps(coaster_spec)})
    assert r.status_code == 200, r.text
    model = r.json()['model']
    assert model['hold_count'] == 3
    pkg_dir = ships / model['id']
    errors = validator.validate_package(pkg_dir)
    assert errors == [], errors

