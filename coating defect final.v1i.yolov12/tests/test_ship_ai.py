"""Tests for integrated AI ship-spec generation (Ollama local + Cloud APIs)."""
import json
import sys
from types import SimpleNamespace

import pytest
import requests

from test_inspection_api import api, login
import inspection_domain
import ship_ai
import ship_importer


SAMPLE_LLM_JSON = {
    'name': 'Tàu Supramax 58.000 DWT (5 hầm, 4 cẩu)',
    'vessel_type': 'Tàu hàng rời Supramax',
    'dwt': 58000,
    'loa_m': 190.0,
    'beam_m': 32.26,
    'depth_m': 18.5,
    'draft_m': 12.8,
    'hold_count': 5,
    'crane_count': 4,
    'colors': {
        'antifouling': [0.54, 0.14, 0.10],
        'hull_upper': [0.10, 0.14, 0.20],
        'deck': [0.22, 0.42, 0.30],
        'hatch': [0.66, 0.20, 0.15],
        'funnel': [0.12, 0.32, 0.58],
    },
}


def _mock_ollama(monkeypatch, content_text: str, status_code: int = 200):
    monkeypatch.setenv('SHIP_AI_PROVIDER', 'ollama')
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: ['gemma4:12b', 'llama3.2:latest'])

    def fake_post(url, json=None, timeout=None):
        assert url.endswith('/api/chat')
        return SimpleNamespace(
            status_code=status_code,
            json=lambda: {'message': {'content': content_text}},
        )

    monkeypatch.setattr(requests, 'post', fake_post)


def test_ai_status_and_ssrf_guard(api, monkeypatch):
    client = api[0]
    login(api)
    monkeypatch.setenv('SHIP_AI_PROVIDER', 'auto')
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    monkeypatch.delenv('GEMINI_API_KEY', raising=False)
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: ['gemma4:12b'])

    r = client.get('/api/ship-models/ai-status')
    assert r.status_code == 200
    st = r.json()
    assert st['ready'] is True and st['provider'] == 'ollama' and st['model'] == 'gemma4:12b'

    # Reject non-loopback OLLAMA_HOST
    monkeypatch.setenv('OLLAMA_HOST', 'http://169.254.169.254:11434')
    with pytest.raises(ship_ai.HTTPException) as exc:
        ship_ai._ollama_url()
    assert exc.value.status_code == 400


def test_ai_spec_preview_clamping_and_permissions(api, tmp_path, monkeypatch):
    client, store, _ = api
    ships = tmp_path / 'ships'
    monkeypatch.setattr(inspection_domain, 'SHIPS_DIR', ships)
    login(api)

    # LLM returns fenced JSON, 0-255 colors and draft >= depth -> must be sanitized cleanly
    messy = dict(SAMPLE_LLM_JSON, draft_m=20.0, colors={
        'antifouling': [128, 32, 24], 'hull_upper': [25, 35, 50],
        'deck': [55, 100, 75], 'hatch': [170, 50, 40], 'funnel': [30, 80, 150],
    })
    _mock_ollama(monkeypatch, '```json\n' + json.dumps(messy) + '\n```')

    assert client.post('/api/ship-models/ai-spec', json={'prompt': '   '}).status_code == 422
    r = client.post('/api/ship-models/ai-spec', json={'prompt': 'Supramax 58000 DWT 5 ham 4 cau', 'build': False})
    assert r.status_code == 200, r.text
    data = r.json()
    assert data['ok'] is True and data['provider'] == 'ollama'
    spec = data['spec']
    assert spec['hold_count'] == 5 and spec['crane_count'] == 4
    assert spec['draft_m'] < spec['depth_m']
    assert all(0.0 <= v <= 1.0 for rgb in spec['colors'].values() for v in rgb)

    # Non-admin inspector is forbidden
    store.add_user('inspector1')
    pw = (store.directory / 'LOGIN_inspector1.txt').read_text().splitlines()[1][10:]
    client.post('/api/logout')
    assert client.post('/api/login', json={'username': 'inspector1', 'password': pw}).status_code == 200
    assert client.post('/api/ship-models/ai-spec', json={'prompt': 'Supramax'}).status_code == 403


def test_ai_spec_build_one_step_creates_validated_3d_package(api, tmp_path, monkeypatch):
    if not ship_importer.find_blender():
        pytest.skip('Blender not available')
    client = api[0]
    ships = tmp_path / 'ships'
    monkeypatch.setattr(inspection_domain, 'SHIPS_DIR', ships)
    login(api)
    _mock_ollama(monkeypatch, json.dumps(SAMPLE_LLM_JSON))

    r = client.post('/api/ship-models/ai-spec', json={'prompt': 'Supramax 58000 DWT', 'build': True})
    assert r.status_code == 200, r.text
    payload = r.json()
    assert payload['ok'] is True
    model = payload['model']
    assert model['hold_count'] == 5
    assert (ships / model['id'] / 'model.glb').is_file()
    assert (ships / model['id'] / 'manifest.json').is_file()


def test_anthropic_refusal_and_structured_output(monkeypatch, tmp_path):
    class FakeRefusalClient:
        def __init__(self, timeout=None):
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        def _create(self, **kwargs):
            assert kwargs['model'] == 'claude-opus-5-5'
            assert kwargs['fallbacks'] == 'default'
            return SimpleNamespace(stop_reason='refusal', content=[])

    class FakeError(Exception):
        pass

    fake_mod = SimpleNamespace(
        Anthropic=FakeRefusalClient,
        AuthenticationError=FakeError,
        RateLimitError=FakeError,
        APITimeoutError=FakeError,
        APIError=FakeError,
    )
    monkeypatch.setitem(sys.modules, 'anthropic', fake_mod)
    with pytest.raises(ship_ai.HTTPException) as exc:
        ship_ai._call_anthropic('test ship', 'claude-opus-5-5')
    assert exc.value.status_code == 422


def test_call_text_llm_plain_text_for_reports(monkeypatch):
    _mock_ollama(monkeypatch, 'Báo cáo kiểm tra hầm số 1: phát hiện 2 vết dầu.')
    res = ship_ai.call_text_llm('Bạn là trợ lý tổng hợp báo cáo.', 'Tổng hợp số liệu kiểm tra.')
    assert res['provider'] == 'ollama'
    assert res['model'] == 'gemma4:12b'
    assert 'Báo cáo kiểm tra hầm số 1' in res['text']

