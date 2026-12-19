"""Tests for integrated AI ship-spec generation (Ollama local + Cloud APIs)."""
import json
import sys
from types import SimpleNamespace

import pytest
import requests

from test_inspection_api import api, login
import ai_config
import inspection_domain
import ship_ai
import ship_importer


@pytest.fixture(autouse=True)
def _isolate_ai_config(tmp_path, monkeypatch):
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', tmp_path / 'ai_config.json')
    monkeypatch.delenv('OPENAI_API_KEY', raising=False)
    monkeypatch.delenv('OPENAI_BASE_URL', raising=False)
    monkeypatch.delenv('OPENAI_SHIP_MODEL', raising=False)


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


def test_ai_config_priority_overrides_env_for_ollama_and_cloud(monkeypatch):
    monkeypatch.setenv('SHIP_AI_PROVIDER', 'ollama')
    monkeypatch.setenv('OLLAMA_MODEL', 'llama3.2:latest')
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: ['gemma4:12b', 'llama3.2:latest'])

    assert ship_ai.ai_status()['model'] == 'llama3.2:latest'

    ai_config.update_config({'provider': 'ollama', 'model': 'gemma4:12b'})
    st = ship_ai.ai_status()
    assert st['ready'] is True
    assert st['provider'] == 'ollama'
    assert st['model'] == 'gemma4:12b'

    ai_config.update_config({
        'provider': 'openai',
        'model': 'deepseek-chat',
        'base_url': 'https://api.deepseek.com/v1/',
        'api_key': 'sk-saved-secret-9999',
    })
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-env-secret-1111')
    monkeypatch.setenv('OPENAI_SHIP_MODEL', 'gpt-4o-mini')
    st_cloud = ship_ai.ai_status()
    assert st_cloud['ready'] is True
    assert st_cloud['provider'] == 'openai'
    assert st_cloud['model'] == 'deepseek-chat'
    rt = ai_config.resolve_runtime_config()['providers']['openai']
    assert rt['api_key'] == 'sk-saved-secret-9999'
    assert rt['key_source'] == 'saved'
    assert rt['base_url'] == 'https://api.deepseek.com/v1'


def test_openai_compatible_call_text_llm_and_ssrf_guard(monkeypatch):
    ai_config.update_config({
        'provider': 'openai',
        'model': 'openai/gpt-4o-mini',
        'base_url': 'https://openrouter.ai/api/v1',
        'api_key': 'sk-or-v1-supersecret1234',
    })
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: [])

    calls = []

    def fake_post(url, headers=None, json=None, timeout=None, allow_redirects=None):
        assert allow_redirects is False
        calls.append((url, headers, dict(json), timeout))
        if len(calls) == 1:
            return SimpleNamespace(status_code=400, json=lambda: {'error': 'response_format unsupported'})
        return SimpleNamespace(
            status_code=200,
            json=lambda: {'choices': [{'message': {'content': '{"ok": true}'}}]},
        )

    monkeypatch.setattr(requests, 'post', fake_post)

    res = ship_ai.call_text_llm(
        'system',
        'user',
        json_schema={'type': 'object'},
        timeout=45,
    )
    assert res['provider'] == 'openai'
    assert res['model'] == 'openai/gpt-4o-mini'
    assert res['text'] == '{"ok": true}'
    assert len(calls) == 2
    assert calls[0][0] == 'https://openrouter.ai/api/v1/chat/completions'
    assert calls[0][1]['Authorization'] == 'Bearer sk-or-v1-supersecret1234'
    assert calls[0][2]['response_format'] == {'type': 'json_object'}
    assert 'response_format' not in calls[1][2]
    assert calls[1][3] == 45

    def fake_redirect(url, headers=None, json=None, timeout=None, allow_redirects=None):
        assert allow_redirects is False
        return SimpleNamespace(status_code=302, json=lambda: {})

    monkeypatch.setattr(requests, 'post', fake_redirect)
    with pytest.raises(ship_ai.HTTPException) as redir_exc:
        ship_ai.call_text_llm('system', 'user')
    assert redir_exc.value.status_code == 502

    def fake_401(url, headers=None, json=None, timeout=None, allow_redirects=None):
        assert allow_redirects is False
        return SimpleNamespace(status_code=401, json=lambda: {})

    monkeypatch.setattr(requests, 'post', fake_401)
    with pytest.raises(ship_ai.HTTPException) as exc:
        ship_ai.call_text_llm('system', 'user')
    assert exc.value.status_code == 502
    assert 'sk-or-v1-supersecret1234' not in exc.value.detail

    for bad_url in (
        'http://api.openai.com/v1',
        'https://169.254.169.254/latest/meta-data',
        'https://127.1/v1',
        'https://0x7f000001/v1',
        'https://2130706433/v1',
        'https://0177.0.0.1/v1',
        'https://0/v1',
        'https://intranet/v1',
    ):
        with pytest.raises(ship_ai.HTTPException) as ssrf_exc:
            ai_config.validate_openai_base_url(bad_url)
        assert ssrf_exc.value.status_code == 422


def test_anthropic_unexpected_exception_sanitized_and_config_replace_retry(monkeypatch):
    class FakeUnexpectedClient:
        def __init__(self, timeout=None, api_key=None):
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            raise RuntimeError('unexpected socket error sk-ant-leak-9999')

    class FakeError(Exception):
        pass

    fake_mod = SimpleNamespace(
        Anthropic=FakeUnexpectedClient,
        AuthenticationError=FakeError,
        RateLimitError=FakeError,
        APITimeoutError=FakeError,
        APIError=FakeError,
    )
    monkeypatch.setitem(sys.modules, 'anthropic', fake_mod)
    with pytest.raises(ship_ai.HTTPException) as exc:
        ship_ai._call_anthropic_text('sys', 'usr', 'claude-opus-5-5', api_key='sk-ant-leak-9999')
    assert exc.value.status_code == 502
    assert 'sk-ant-leak-9999' not in exc.value.detail

    # Windows os.replace retry on transient PermissionError
    import os
    real_replace = os.replace
    attempts = {'n': 0}

    def flaky_replace(src, dst):
        attempts['n'] += 1
        if attempts['n'] < 3:
            raise PermissionError('transient lock')
        return real_replace(src, dst)

    monkeypatch.setattr(os, 'replace', flaky_replace)
    pub = ai_config.update_config({'provider': 'ollama', 'model': 'gemma4:12b'})
    assert pub['provider'] == 'ollama'
    assert attempts['n'] == 3


def test_call_text_llm_auto_provider_matches_none(monkeypatch):
    # 1) Configured/ready: 'auto' and ' AUTO ' route identically to provider=None
    _mock_ollama(monkeypatch, 'Auto provider OK')
    res_none = ship_ai.call_text_llm('sys', 'usr', provider=None)
    res_auto = ship_ai.call_text_llm('sys', 'usr', provider='auto')
    res_upper = ship_ai.call_text_llm('sys', 'usr', provider=' AUTO ')
    assert res_auto == res_none
    assert res_upper == res_none
    assert res_auto['provider'] == 'ollama'
    assert res_auto['text'] == 'Auto provider OK'

    # 2) Unconfigured/unready: 'auto' and ' AUTO ' raise 503 with status['detail'], not missing-'auto'
    monkeypatch.setattr(ai_config, 'load_dotenv_if_present', lambda: None)
    for env_key in ('ANTHROPIC_API_KEY', 'GEMINI_API_KEY', 'OPENAI_API_KEY', 'OLLAMA_HOST', 'OLLAMA_MODEL'):
        monkeypatch.delenv(env_key, raising=False)
    monkeypatch.setenv('SHIP_AI_PROVIDER', 'auto')
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: [])
    st = ship_ai.ai_status()
    assert st['ready'] is False

    for prov in (None, 'auto', ' AUTO '):
        with pytest.raises(ship_ai.HTTPException) as exc:
            ship_ai.call_text_llm('sys', 'usr', provider=prov)
        assert exc.value.status_code == 503
        assert exc.value.detail == st['detail']
        assert 'Nguồn AI "auto"' not in exc.value.detail

    # Explicit unknown provider still reports unavailable provider name
    with pytest.raises(ship_ai.HTTPException) as exc_bad:
        ship_ai.call_text_llm('sys', 'usr', provider='nonexistent')
    assert exc_bad.value.status_code == 503
    assert 'nonexistent' in exc_bad.value.detail

