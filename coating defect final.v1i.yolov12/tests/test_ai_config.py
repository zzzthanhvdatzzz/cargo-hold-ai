"""Mocked acceptance and unit tests for ai_config, ship_ai integration, and /api/ai-config RBAC."""
import builtins
from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ai_config
import server
import ship_ai
from test_inspection_api import api, login


AI_ENV_KEYS = (
    'SHIP_AI_PROVIDER',
    'OLLAMA_HOST',
    'OLLAMA_MODEL',
    'ANTHROPIC_API_KEY',
    'CLAUDE_SHIP_MODEL',
    'GEMINI_API_KEY',
    'GEMINI_SHIP_MODEL',
    'OPENAI_API_KEY',
    'OPENAI_SHIP_MODEL',
    'OPENAI_BASE_URL',
)


@pytest.fixture(autouse=True)
def _isolate_ai_env(tmp_path, monkeypatch, request):
    target = (
        tmp_path / 'private' / 'ai_config.json'
        if 'api' in request.fixturenames
        else tmp_path / 'ai_config.json'
    )
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', target)
    monkeypatch.setattr(ai_config, 'load_dotenv_if_present', lambda: None)
    for key in AI_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    return target


def _login_inspector(api_tuple, username: str = 'inspector1'):
    client, store, _ = api_tuple
    store.add_user(username)
    pw = (store.directory / f'LOGIN_{username}.txt').read_text().splitlines()[1][10:]
    client.post('/api/logout')
    res = client.post('/api/login', json={'username': username, 'password': pw})
    assert res.status_code == 200
    return client


def _fake_anthropic_module(response_text: str = 'OK', error_kind: str | None = None, error_msg: str = '', capture: dict | None = None):
    import importlib.machinery

    class FakeAuthError(Exception):
        pass

    class FakeRateLimitError(Exception):
        pass

    class FakeTimeoutError(Exception):
        pass

    class FakeAPIError(Exception):
        pass

    err_map = {
        'auth': FakeAuthError,
        'rate': FakeRateLimitError,
        'timeout': FakeTimeoutError,
        'api': FakeAPIError,
    }

    class FakeClient:
        def __init__(self, **kwargs):
            if capture is not None:
                capture['client_kwargs'] = kwargs
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            if capture is not None:
                capture['create_kwargs'] = kwargs
            if error_kind is not None:
                raise err_map[error_kind](error_msg)
            return SimpleNamespace(
                stop_reason='end_turn',
                content=[SimpleNamespace(type='text', text=response_text)],
            )

    return SimpleNamespace(
        __spec__=importlib.machinery.ModuleSpec('anthropic', None),
        Anthropic=FakeClient,
        AuthenticationError=FakeAuthError,
        RateLimitError=FakeRateLimitError,
        APITimeoutError=FakeTimeoutError,
        APIError=FakeAPIError,
    )


def _fake_gemini_module(response_text: str = 'OK', error: Exception | None = None, capture: dict | None = None):
    import importlib.machinery

    class FakeAPIError(Exception):
        def __init__(self, code: int, message: str = ''):
            super().__init__(f'{code} {message}')
            self.code = code

    class FakeHttpOptions:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeGenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeClient:
        def __init__(self, **kwargs):
            if capture is not None:
                capture['client_kwargs'] = kwargs
            self.models = SimpleNamespace(generate_content=self._generate)

        def _generate(self, **kwargs):
            if capture is not None:
                capture['generate_kwargs'] = kwargs
            if error is not None:
                raise error
            return SimpleNamespace(text=response_text)

    genai_mod = SimpleNamespace(
        __spec__=importlib.machinery.ModuleSpec('google.genai', None),
        Client=FakeClient,
    )
    types_mod = SimpleNamespace(
        __spec__=importlib.machinery.ModuleSpec('google.genai.types', None),
        GenerateContentConfig=FakeGenerateContentConfig,
        HttpOptions=FakeHttpOptions,
    )
    errors_mod = SimpleNamespace(
        __spec__=importlib.machinery.ModuleSpec('google.genai.errors', None),
        APIError=FakeAPIError,
    )
    google_pkg = SimpleNamespace(
        __spec__=importlib.machinery.ModuleSpec('google', None),
        __path__=[],
        genai=genai_mod,
    )
    genai_mod.types = types_mod
    genai_mod.errors = errors_mod
    return google_pkg, genai_mod, types_mod, errors_mod


def _block_import(monkeypatch, prefix: str):
    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == prefix or name.startswith(prefix + '.'):
            raise ImportError(f'No module named {name}')
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, '__import__', guarded_import)


def _assert_secret_absent(secret: str, *items):
    for item in items:
        assert secret not in str(item)


# ---------------------------------------------------------------------------
# 1. Storage, permissions & corrupt JSON fallback
# ---------------------------------------------------------------------------


def test_storage_permissions_and_default_path(tmp_path, monkeypatch):
    target = tmp_path / 'sub' / 'ai_config.json'
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', target)

    chmod_calls = []
    real_chmod = os.chmod

    def spy_chmod(path, mode):
        chmod_calls.append((Path(path), mode & 0o777))
        return real_chmod(path, mode)

    monkeypatch.setattr(os, 'chmod', spy_chmod)

    ai_config.update_config({
        'provider': 'openai',
        'model': 'gpt-4o-mini',
        'api_key': 'sk-test-secret-1234',
        'base_url': 'https://openrouter.ai/api/v1',
    })

    assert target.is_file()
    assert any(p == target and mode == 0o600 for p, mode in chmod_calls)
    if os.name != 'nt':
        assert (target.stat().st_mode & 0o777) == 0o600

    saved = json.loads(target.read_text(encoding='utf-8'))
    assert saved['provider'] == 'openai'
    assert saved['providers']['openai']['api_key'] == 'sk-test-secret-1234'

    # When CONFIG_PATH is None and server._store is initialized, default_config_path uses store.directory.
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', None)
    monkeypatch.setattr(server, '_store', SimpleNamespace(directory=tmp_path / 'store_dir'))
    assert ai_config.default_config_path() == tmp_path / 'store_dir' / 'ai_config.json'


@pytest.mark.parametrize('raw_content', ['{corrupt json', '["not-a-dict"]', ''])
def test_corrupt_json_falls_back_safely(tmp_path, monkeypatch, raw_content):
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda *a, **kw: [])
    target = tmp_path / 'ai_config.json'
    target.write_text(raw_content, encoding='utf-8')
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', target)

    raw = ai_config.load_raw_config()
    assert isinstance(raw, dict)
    runtime = ai_config.resolve_runtime_config()
    assert runtime['provider'] == 'auto'
    public = ai_config.get_public_config(ollama_models=[])
    assert public['provider'] == 'auto'
    assert ship_ai.ai_status()['ready'] is False


def test_unknown_keys_ignored_on_load(tmp_path, monkeypatch):
    target = tmp_path / 'ai_config.json'
    target.write_text(json.dumps({
        'version': 1,
        'provider': 'gemini',
        'extra_root': 'ignored',
        'providers': {
            'gemini': {'model': 'gemini-2.5-pro', 'api_key': 'gem-key-9876', 'extra': 123},
            'unknown_provider': {'model': 'foo'},
        },
    }), encoding='utf-8')
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', target)

    runtime = ai_config.resolve_runtime_config()
    assert runtime['provider'] == 'gemini'
    assert runtime['providers']['gemini']['model'] == 'gemini-2.5-pro'
    assert runtime['providers']['gemini']['api_key'] == 'gem-key-9876'
    assert 'unknown_provider' not in runtime['providers']


# ---------------------------------------------------------------------------
# 2. Resolution priority, key masking & partial update semantics
# ---------------------------------------------------------------------------


def test_resolution_priority_saved_over_env_over_default(monkeypatch):
    monkeypatch.setenv('SHIP_AI_PROVIDER', 'anthropic')
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-env-0001')
    monkeypatch.setenv('CLAUDE_SHIP_MODEL', 'claude-haiku-5-5')
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-openai-env-0002')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    monkeypatch.setenv('OLLAMA_HOST', 'http://localhost:11434')

    # Env wins when ai_config.json has no saved values
    env_resolved = ai_config.resolve_runtime_config()
    assert env_resolved['provider'] == 'anthropic'
    assert env_resolved['providers']['anthropic']['api_key'] == 'sk-ant-env-0001'
    assert env_resolved['providers']['anthropic']['key_source'] == 'env'
    assert env_resolved['providers']['anthropic']['model'] == 'claude-haiku-5-5'
    assert env_resolved['providers']['openai']['key_source'] == 'env'
    assert env_resolved['providers']['ollama']['host'] == 'http://localhost:11434'

    # Saved ai_config.json overrides env
    ai_config.update_config({
        'provider': 'openai',
        'model': 'deepseek-chat',
        'api_key': 'sk-saved-key-9999',
        'base_url': 'https://api.deepseek.com/v1',
    })
    saved_resolved = ai_config.resolve_runtime_config()
    assert saved_resolved['provider'] == 'openai'
    assert saved_resolved['providers']['openai']['api_key'] == 'sk-saved-key-9999'
    assert saved_resolved['providers']['openai']['key_source'] == 'saved'
    assert saved_resolved['providers']['openai']['model'] == 'deepseek-chat'
    assert saved_resolved['providers']['openai']['base_url'] == 'https://api.deepseek.com/v1'

    # Deleting saved key falls back to env key if present
    after_del = ai_config.delete_provider_key('openai')
    assert after_del['providers']['openai']['key_source'] == 'env'
    assert after_del['providers']['openai']['has_key'] is True
    assert ai_config.resolve_runtime_config()['providers']['openai']['api_key'] == 'sk-openai-env-0002'


@pytest.mark.parametrize('raw,expected', [
    (None, ''),
    ('', ''),
    ('abc', '***'),
    ('123456', '******'),
    ('sk-123456789a2f', 'sk-...9a2f'),
    ('sk-ant-api03-abcdef9a2f', 'sk-...9a2f'),
    ('AIzaSyD1234567890wxyz', '...wxyz'),
])
def test_mask_api_key(raw, expected):
    assert ai_config.mask_api_key(raw) == expected


def test_update_semantics_preserve_blank_key_auto_clear_and_reset():
    # Save initial openai config with key
    ai_config.update_config({
        'provider': 'openai',
        'model': 'gpt-4o-mini',
        'api_key': 'sk-proj-initial7777',
        'base_url': 'https://openrouter.ai/api/v1',
    })

    # Updating model with blank/None/omitted api_key preserves saved key; omitted base_url preserves base_url
    pub1 = ai_config.update_config({'provider': 'openai', 'model': 'gpt-4o', 'api_key': '   '})
    assert pub1['providers']['openai']['model'] == 'gpt-4o'
    assert pub1['providers']['openai']['base_url'] == 'https://openrouter.ai/api/v1'
    assert pub1['providers']['openai']['has_key'] is True
    assert pub1['providers']['openai']['key_source'] == 'saved'
    assert ai_config.resolve_runtime_config()['providers']['openai']['api_key'] == 'sk-proj-initial7777'

    # provider='auto' updates only top-level provider without clearing provider sub-configs
    pub_auto = ai_config.update_config({'provider': 'auto'})
    assert pub_auto['provider'] == 'auto'
    assert pub_auto['providers']['openai']['model'] == 'gpt-4o'
    assert pub_auto['providers']['openai']['has_key'] is True
    assert ai_config.resolve_runtime_config()['providers']['openai']['api_key'] == 'sk-proj-initial7777'

    # Explicit "" resets model and base_url; clear_key=True clears saved key
    pub_clear = ai_config.update_config({
        'provider': 'openai',
        'model': '',
        'base_url': '',
        'clear_key': True,
    })
    assert pub_clear['providers']['openai']['has_key'] is False
    assert pub_clear['providers']['openai']['key_source'] == 'none'
    assert pub_clear['providers']['openai']['base_url'] == 'https://api.openai.com/v1'
    assert ai_config.load_raw_config()['providers']['openai']['base_url'] == ''
    assert ai_config.resolve_runtime_config()['providers']['openai']['api_key'] == ''

    # delete_provider_key rejects non-cloud providers
    with pytest.raises(ai_config.HTTPException) as exc:
        ai_config.delete_provider_key('ollama')
    assert exc.value.status_code == 422


def test_concurrent_update_and_load_no_corruption_or_permission_error():
    def worker(idx: int):
        for step in range(10):
            ai_config.update_config({
                'provider': 'openai',
                'model': f'gpt-4o-t{idx}-s{step}',
                'api_key': f'sk-thread-{idx:02d}-{step:02d}-abcd',
            })
            loaded = ai_config.load_raw_config()
            assert loaded['provider'] == 'openai'
            assert loaded['providers']['openai']['api_key'].startswith('sk-thread-')

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(worker, i) for i in range(6)]
        for f in futures:
            f.result()

    final = ai_config.load_raw_config()
    assert final['provider'] == 'openai'
    assert final['providers']['openai']['model'].startswith('gpt-4o-t')


# ---------------------------------------------------------------------------
# 3. SSRF & input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('raw,expected', [
    (None, 'http://127.0.0.1:11434'),
    ('', 'http://127.0.0.1:11434'),
    ('127.0.0.1:11434', 'http://127.0.0.1:11434'),
    ('http://localhost:11434/', 'http://localhost:11434'),
    ('http://[::1]:11434/', 'http://[::1]:11434'),
])
def test_validate_ollama_host_allows_loopback(raw, expected):
    assert ai_config.validate_ollama_host(raw) == expected


@pytest.mark.parametrize('bad_host', [
    'http://169.254.169.254:11434',
    'http://10.0.0.1:11434',
    'https://example.com',
    'ftp://localhost:11434',
    'http://user:pass@127.0.0.1:11434',
])
def test_validate_ollama_host_rejects_ssrf_and_creds(bad_host):
    with pytest.raises(ai_config.HTTPException) as exc:
        ai_config.validate_ollama_host(bad_host)
    assert exc.value.status_code == 400


@pytest.mark.parametrize('raw,expected', [
    (None, ''),
    ('', ''),
    ('https://api.openai.com/v1/', 'https://api.openai.com/v1'),
    ('https://openrouter.ai/api/v1', 'https://openrouter.ai/api/v1'),
])
def test_validate_openai_base_url_allows_valid_https(raw, expected):
    assert ai_config.validate_openai_base_url(raw) == expected


@pytest.mark.parametrize('bad_url', [
    'http://api.openai.com/v1',
    'file:///etc/passwd',
    'https://localhost/v1',
    'https://127.0.0.1/v1',
    'https://[::1]/v1',
    'https://169.254.169.254/latest/meta-data',
    'https://10.0.0.1/v1',
    'https://192.168.1.10/v1',
    'https://service.local/v1',
    'https://llm.internal/v1',
    'https://user:pass@api.openai.com/v1',
    'https://api.openai.com/v1?token=1',
    'https://127.1/v1',
    'https://0x7f000001/v1',
    'https://2130706433/v1',
    'https://0177.0.0.1/v1',
    'https://intranet/v1',
])
def test_validate_openai_base_url_rejects_ssrf_and_schemes(bad_url):
    with pytest.raises(ai_config.HTTPException) as exc:
        ai_config.validate_openai_base_url(bad_url)
    assert exc.value.status_code == 422


@pytest.mark.parametrize('payload', [
    {'provider': 'openai', 'api_key': 'sk-bad\nkey'},
    {'provider': 'openai', 'api_key': 'sk-bad\x00key'},
    {'provider': 'openai', 'api_key': 'x' * 513},
    {'provider': 'openai', 'model': 'gpt-4o\r\n'},
    {'provider': 'openai', 'model': 'gpt-4o\x07'},
    {'provider': 'openai', 'model': 'm' * 161},
])
def test_rejects_control_chars_and_oversized_inputs(payload):
    with pytest.raises(ai_config.HTTPException) as exc:
        ai_config.update_config(payload)
    assert exc.value.status_code == 422


# ---------------------------------------------------------------------------
# 4. ship_ai.py integration (mocked HTTP / SDKs)
# ---------------------------------------------------------------------------


def test_call_text_llm_signature_and_priority_over_env(monkeypatch, caplog):
    sig = inspect.signature(ship_ai.call_text_llm)
    assert list(sig.parameters.keys()) == [
        'system_prompt', 'user_prompt', 'provider', 'model', 'json_schema', 'timeout',
    ]
    assert sig.parameters['provider'].default is None
    assert sig.parameters['model'].default is None
    assert sig.parameters['json_schema'].default is None
    assert sig.parameters['timeout'].default == 120

    # 1) Ollama: saved model in ai_config overrides OLLAMA_MODEL env
    monkeypatch.setenv('SHIP_AI_PROVIDER', 'ollama')
    monkeypatch.setenv('OLLAMA_MODEL', 'llama3.2:latest')
    ai_config.update_config({'provider': 'ollama', 'model': 'gemma4:12b'})
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: ['llama3.2:latest', 'gemma4:12b'])

    def fake_ollama_post(url, json=None, timeout=None):
        assert url == 'http://127.0.0.1:11434/api/chat'
        assert json['model'] == 'gemma4:12b'
        return SimpleNamespace(status_code=200, json=lambda: {'message': {'content': 'Ollama OK'}})

    monkeypatch.setattr(requests, 'post', fake_ollama_post)
    res_ollama = ship_ai.call_text_llm('sys', 'usr')
    assert set(res_ollama.keys()) == {'provider', 'label', 'model', 'text'}
    assert res_ollama['provider'] == 'ollama' and res_ollama['model'] == 'gemma4:12b' and res_ollama['text'] == 'Ollama OK'

    # 2) Anthropic: saved key/model overrides ANTHROPIC_API_KEY / CLAUDE_SHIP_MODEL env
    monkeypatch.setenv('ANTHROPIC_API_KEY', 'sk-ant-env-1111')
    monkeypatch.setenv('CLAUDE_SHIP_MODEL', 'claude-haiku-5-5')
    saved_ant_key = 'sk-ant-saved-secret-2222'
    ai_config.update_config({'provider': 'anthropic', 'model': 'claude-sonnet-5-5', 'api_key': saved_ant_key})
    monkeypatch.setattr(ship_ai, '_has_package', lambda name: name == 'anthropic')
    ant_capture = {}
    monkeypatch.setitem(sys.modules, 'anthropic', _fake_anthropic_module('Claude OK', capture=ant_capture))

    with caplog.at_level(logging.DEBUG):
        res_ant = ship_ai.call_text_llm('sys', 'usr')
    assert res_ant == {'provider': 'anthropic', 'label': 'Claude API', 'model': 'claude-sonnet-5-5', 'text': 'Claude OK'}
    assert ant_capture['client_kwargs']['api_key'] == saved_ant_key
    assert ant_capture['create_kwargs']['model'] == 'claude-sonnet-5-5'
    _assert_secret_absent(saved_ant_key, caplog.text)

    # 3) Gemini: saved key/model overrides GEMINI_API_KEY / GEMINI_SHIP_MODEL env
    monkeypatch.setenv('GEMINI_API_KEY', 'gem-env-3333')
    monkeypatch.setenv('GEMINI_SHIP_MODEL', 'gemini-2.5-flash')
    saved_gem_key = 'gem-saved-secret-4444'
    ai_config.update_config({'provider': 'gemini', 'model': 'gemini-2.5-pro', 'api_key': saved_gem_key})
    monkeypatch.setattr(ship_ai, '_has_package', lambda name: name == 'google.genai')
    gem_capture = {}
    g_pkg, g_genai, g_types, g_errors = _fake_gemini_module('Gemini OK', capture=gem_capture)
    monkeypatch.setitem(sys.modules, 'google', g_pkg)
    monkeypatch.setitem(sys.modules, 'google.genai', g_genai)
    monkeypatch.setitem(sys.modules, 'google.genai.types', g_types)
    monkeypatch.setitem(sys.modules, 'google.genai.errors', g_errors)

    with caplog.at_level(logging.DEBUG):
        res_gem = ship_ai.call_text_llm('sys', 'usr')
    assert res_gem == {'provider': 'gemini', 'label': 'Gemini API', 'model': 'gemini-2.5-pro', 'text': 'Gemini OK'}
    assert gem_capture['client_kwargs']['api_key'] == saved_gem_key
    assert gem_capture['generate_kwargs']['model'] == 'gemini-2.5-pro'
    _assert_secret_absent(saved_gem_key, caplog.text)

    # 4) OpenAI-compatible: saved key/model/base_url overrides env, retries without response_format on 400
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-env-5555')
    monkeypatch.setenv('OPENAI_BASE_URL', 'https://api.openai.com/v1')
    monkeypatch.setenv('OPENAI_SHIP_MODEL', 'gpt-4o')
    saved_oai_key = 'sk-oai-saved-secret-6666'
    ai_config.update_config({
        'provider': 'openai',
        'model': 'deepseek-chat',
        'api_key': saved_oai_key,
        'base_url': 'https://api.deepseek.com/v1',
    })
    oai_calls = []

    def fake_oai_post(url, headers=None, json=None, timeout=None):
        oai_calls.append({'url': url, 'headers': headers, 'json': dict(json), 'timeout': timeout})
        if len(oai_calls) == 1:
            return SimpleNamespace(status_code=400, json=lambda: {'error': {'message': 'unsupported response_format'}})
        return SimpleNamespace(
            status_code=200,
            json=lambda: {'choices': [{'message': {'content': '{"ok": true}'}}]},
        )

    monkeypatch.setattr(requests, 'post', fake_oai_post)
    with caplog.at_level(logging.DEBUG):
        res_oai = ship_ai.call_text_llm('sys', 'usr', json_schema={'type': 'object'})
    assert res_oai['provider'] == 'openai' and res_oai['model'] == 'deepseek-chat'
    assert oai_calls[0]['url'] == 'https://api.deepseek.com/v1/chat/completions'
    assert oai_calls[0]['headers']['Authorization'] == f'Bearer {saved_oai_key}'
    assert 'response_format' in oai_calls[0]['json']
    assert 'response_format' not in oai_calls[1]['json']
    _assert_secret_absent(saved_oai_key, caplog.text)


def test_call_text_llm_never_leaks_key_on_error(monkeypatch, caplog):
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda *a, **kw: [])
    secret = 'sk-super-secret-leak-check-9999'
    ai_config.update_config({'provider': 'openai', 'model': 'gpt-4o-mini', 'api_key': secret})

    def fake_fail(url, headers=None, json=None, timeout=None):
        return SimpleNamespace(status_code=401, json=lambda: {'error': {'message': f'bad key {secret}'}})

    monkeypatch.setattr(requests, 'post', fake_fail)
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ship_ai.HTTPException) as exc:
            ship_ai.call_text_llm('sys', 'usr')
    assert exc.value.status_code == 502
    _assert_secret_absent(secret, exc.value.detail, caplog.text)


def test_openai_disables_redirects_and_rejects_3xx(monkeypatch):
    secret = 'sk-oai-redirect-secret-1111'
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None, allow_redirects=True):
        seen['allow_redirects'] = allow_redirects
        return SimpleNamespace(status_code=302, json=lambda: {})

    monkeypatch.setattr(requests, 'post', fake_post)
    with pytest.raises(ship_ai.HTTPException) as exc:
        ship_ai._call_openai_text(
            'sys', 'usr', 'gpt-4o-mini',
            api_key=secret, base_url='https://api.openai.com/v1',
        )
    assert seen['allow_redirects'] is False
    assert exc.value.status_code == 502
    _assert_secret_absent(secret, exc.value.detail)


def test_anthropic_unexpected_runtime_error_sanitized(monkeypatch):
    secret = 'sk-ant-unexpected-secret-2222'
    mod = _fake_anthropic_module('OK')

    def boom(**kwargs):
        raise RuntimeError(f'connection failed with {secret}')

    class BoomClient(mod.Anthropic):
        def _create(self, **kwargs):
            return boom(**kwargs)

    mod.Anthropic = BoomClient
    monkeypatch.setitem(sys.modules, 'anthropic', mod)
    with pytest.raises(ship_ai.HTTPException) as exc:
        ship_ai._call_anthropic_text('sys', 'usr', 'claude-opus-5-5', api_key=secret)
    assert exc.value.status_code == 502
    _assert_secret_absent(secret, exc.value.detail)


def test_ai_connection_ollama_success_and_errors(monkeypatch):
    # Success: /api/tags + /api/chat
    monkeypatch.setattr(
        requests,
        'get',
        lambda url, timeout=None: SimpleNamespace(status_code=200, json=lambda: {'models': [{'name': 'gemma4:12b'}]}),
    )
    monkeypatch.setattr(
        requests,
        'post',
        lambda url, json=None, timeout=None: SimpleNamespace(status_code=200, json=lambda: {'message': {'content': 'OK'}}),
    )
    res = ship_ai.test_ai_connection({'provider': 'ollama', 'model': 'gemma4:12b', 'host': 'http://127.0.0.1:11434'})
    assert res['ok'] is True and res['provider'] == 'ollama' and res['model'] == 'gemma4:12b'

    # Connection error
    def raise_conn(*args, **kwargs):
        raise requests.ConnectionError('connection refused')

    monkeypatch.setattr(requests, 'get', raise_conn)
    monkeypatch.setattr(requests, 'post', raise_conn)
    with pytest.raises(ship_ai.HTTPException) as exc_conn:
        ship_ai.test_ai_connection({'provider': 'ollama', 'model': 'gemma4:12b'})
    assert exc_conn.value.status_code in {502, 503}

    # Timeout
    monkeypatch.setattr(
        requests,
        'get',
        lambda url, timeout=None: SimpleNamespace(status_code=200, json=lambda: {'models': [{'name': 'gemma4:12b'}]}),
    )

    def raise_timeout(*args, **kwargs):
        raise requests.Timeout('timed out')

    monkeypatch.setattr(requests, 'post', raise_timeout)
    with pytest.raises(ship_ai.HTTPException) as exc_to:
        ship_ai.test_ai_connection({'provider': 'ollama', 'model': 'gemma4:12b'})
    assert exc_to.value.status_code == 504


def test_ai_connection_anthropic_success_errors_and_missing_sdk(monkeypatch):
    secret = 'sk-ant-test-secret-8888'
    monkeypatch.setattr(ship_ai, '_has_package', lambda name: name == 'anthropic')

    # Success
    monkeypatch.setitem(sys.modules, 'anthropic', _fake_anthropic_module('OK'))
    res = ship_ai.test_ai_connection({'provider': 'anthropic', 'model': 'claude-opus-5-5', 'api_key': secret})
    assert res['ok'] is True and res['provider'] == 'anthropic'

    # Auth 401 -> 502, RateLimit 429 -> 429, Timeout -> 504
    for kind, expected_code in [('auth', 502), ('rate', 429), ('timeout', 504)]:
        monkeypatch.setitem(sys.modules, 'anthropic', _fake_anthropic_module(error_kind=kind, error_msg='boom ' + secret))
        with pytest.raises(ship_ai.HTTPException) as exc:
            ship_ai.test_ai_connection({'provider': 'anthropic', 'model': 'claude-opus-5-5', 'api_key': secret})
        assert exc.value.status_code == expected_code
        _assert_secret_absent(secret, exc.value.detail)

    # Missing SDK -> 503
    _block_import(monkeypatch, 'anthropic')
    monkeypatch.setattr(ship_ai, '_has_package', lambda name: False)
    with pytest.raises(ship_ai.HTTPException) as exc_pkg:
        ship_ai.test_ai_connection({'provider': 'anthropic', 'model': 'claude-opus-5-5', 'api_key': secret})
    assert exc_pkg.value.status_code == 503
    _assert_secret_absent(secret, exc_pkg.value.detail)


def test_ai_connection_gemini_success_errors_and_missing_sdk(monkeypatch):
    secret = 'gem-test-secret-7777'
    monkeypatch.setattr(ship_ai, '_has_package', lambda name: name == 'google.genai')

    # Success
    g_pkg, g_genai, g_types, g_errors = _fake_gemini_module('OK')
    monkeypatch.setitem(sys.modules, 'google', g_pkg)
    monkeypatch.setitem(sys.modules, 'google.genai', g_genai)
    monkeypatch.setitem(sys.modules, 'google.genai.types', g_types)
    monkeypatch.setitem(sys.modules, 'google.genai.errors', g_errors)
    res = ship_ai.test_ai_connection({'provider': 'gemini', 'model': 'gemini-2.5-flash', 'api_key': secret})
    assert res['ok'] is True and res['provider'] == 'gemini'

    # 401/403 -> 502, 429 -> 429, timeout -> 504
    for err, expected_code in [
        (g_errors.APIError(401, 'invalid key ' + secret), 502),
        (g_errors.APIError(403, 'forbidden ' + secret), 502),
        (g_errors.APIError(429, 'quota exceeded'), 429),
        (TimeoutError('timed out'), 504),
    ]:
        gp, gg, gt, ge = _fake_gemini_module(error=err)
        monkeypatch.setitem(sys.modules, 'google', gp)
        monkeypatch.setitem(sys.modules, 'google.genai', gg)
        monkeypatch.setitem(sys.modules, 'google.genai.types', gt)
        monkeypatch.setitem(sys.modules, 'google.genai.errors', ge)
        with pytest.raises(ship_ai.HTTPException) as exc:
            ship_ai.test_ai_connection({'provider': 'gemini', 'model': 'gemini-2.5-flash', 'api_key': secret})
        assert exc.value.status_code == expected_code
        _assert_secret_absent(secret, exc.value.detail)

    # Missing SDK -> 503
    _block_import(monkeypatch, 'google.genai')
    monkeypatch.setattr(ship_ai, '_has_package', lambda name: False)
    with pytest.raises(ship_ai.HTTPException) as exc_pkg:
        ship_ai.test_ai_connection({'provider': 'gemini', 'model': 'gemini-2.5-flash', 'api_key': secret})
    assert exc_pkg.value.status_code == 503
    _assert_secret_absent(secret, exc_pkg.value.detail)


def test_ai_connection_openai_success_and_errors(monkeypatch):
    secret = 'sk-oai-test-secret-5555'

    monkeypatch.setattr(
        requests,
        'post',
        lambda url, headers=None, json=None, timeout=None: SimpleNamespace(
            status_code=200,
            json=lambda: {'choices': [{'message': {'content': 'OK'}}]},
        ),
    )
    res = ship_ai.test_ai_connection({
        'provider': 'openai',
        'model': 'gpt-4o-mini',
        'api_key': secret,
        'base_url': 'https://openrouter.ai/api/v1',
    })
    assert res['ok'] is True and res['provider'] == 'openai'

    for status_code, expected in [(401, 502), (403, 502), (429, 429)]:
        monkeypatch.setattr(
            requests,
            'post',
            lambda url, headers=None, json=None, timeout=None, sc=status_code: SimpleNamespace(
                status_code=sc,
                json=lambda: {'error': {'message': secret}},
            ),
        )
        with pytest.raises(ship_ai.HTTPException) as exc:
            ship_ai.test_ai_connection({'provider': 'openai', 'model': 'gpt-4o-mini', 'api_key': secret})
        assert exc.value.status_code == expected
        _assert_secret_absent(secret, exc.value.detail)

    def raise_timeout(*args, **kwargs):
        raise requests.Timeout('timeout')

    monkeypatch.setattr(requests, 'post', raise_timeout)
    with pytest.raises(ship_ai.HTTPException) as exc_to:
        ship_ai.test_ai_connection({'provider': 'openai', 'model': 'gpt-4o-mini', 'api_key': secret})
    assert exc_to.value.status_code == 504
    _assert_secret_absent(secret, exc_to.value.detail)


# ---------------------------------------------------------------------------
# 5. API endpoint RBAC & security
# ---------------------------------------------------------------------------


def test_ai_config_endpoints_require_auth_and_same_origin(api):
    client, _, _ = api
    assert client.get('/api/ai-config').status_code == 401
    assert client.put('/api/ai-config', json={'provider': 'auto'}).status_code == 401
    assert client.delete('/api/ai-config/keys/openai').status_code == 401
    assert client.post('/api/ai-config/test', json={'provider': 'ollama'}).status_code == 401

    login(api)
    evil = {'Origin': 'https://evil.example'}
    assert client.put('/api/ai-config', json={'provider': 'auto'}, headers=evil).status_code == 403
    assert client.delete('/api/ai-config/keys/openai', headers=evil).status_code == 403
    assert client.post('/api/ai-config/test', json={'provider': 'ollama'}, headers=evil).status_code == 403


def test_ai_config_inspector_read_only_and_masked(api, monkeypatch):
    client = api[0]
    secret = 'sk-admin-secret-abcd1234'
    login(api)
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: [])

    put_res = client.put('/api/ai-config', json={
        'provider': 'openai',
        'model': 'gpt-4o-mini',
        'api_key': secret,
        'base_url': 'https://openrouter.ai/api/v1',
    })
    assert put_res.status_code == 200, put_res.text
    _assert_secret_absent(secret, put_res.text, dict(put_res.headers))

    _login_inspector(api)
    get_res = client.get('/api/ai-config')
    assert get_res.status_code == 200, get_res.text
    assert get_res.headers.get('cache-control') == 'no-store'
    _assert_secret_absent(secret, get_res.text, dict(get_res.headers))
    body = get_res.json()
    assert body['providers']['openai']['has_key'] is True
    assert body['providers']['openai']['key_source'] == 'saved'
    assert body['providers']['openai']['key_masked'].endswith('1234')

    assert client.put('/api/ai-config', json={'provider': 'ollama'}).status_code == 403
    assert client.delete('/api/ai-config/keys/openai').status_code == 403
    assert client.post('/api/ai-config/test', json={'provider': 'openai'}).status_code == 403


def test_ai_config_admin_crud_test_and_validation(api, monkeypatch):
    client, _, _ = api
    secret = 'sk-admin-live-mock-9a2f'
    login(api)
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: ['gemma4:12b'])

    # Unknown keys rejected
    assert client.put('/api/ai-config', json={'provider': 'openai', 'unknown_field': 1}).status_code == 422

    # Save OpenAI config with masked key
    saved = client.put('/api/ai-config', json={
        'provider': 'openai',
        'model': 'gpt-4o-mini',
        'api_key': secret,
        'base_url': 'https://openrouter.ai/api/v1',
    })
    assert saved.status_code == 200, saved.text
    _assert_secret_absent(secret, saved.text, dict(saved.headers))
    saved_json = saved.json()
    assert saved_json['ok'] is True
    assert saved_json['provider'] == 'openai'
    assert saved_json['providers']['openai']['has_key'] is True
    assert saved_json['providers']['openai']['key_masked'] == 'sk-...9a2f'
    assert saved_json['active']['provider'] == 'openai'
    assert saved_json['active']['ready'] is True

    # Blank api_key preserves saved key when changing model
    updated = client.put('/api/ai-config', json={
        'provider': 'openai',
        'model': 'gpt-4o',
        'api_key': '',
    })
    assert updated.status_code == 200, updated.text
    _assert_secret_absent(secret, updated.text)
    assert updated.json()['providers']['openai']['model'] == 'gpt-4o'
    assert updated.json()['providers']['openai']['has_key'] is True
    assert ai_config.resolve_runtime_config()['providers']['openai']['api_key'] == secret

    # POST /api/ai-config/test works (mocked) using saved key when api_key omitted
    captured_auth = []

    def fake_post(url, headers=None, json=None, timeout=None):
        captured_auth.append((url, headers.get('Authorization')))
        return SimpleNamespace(status_code=200, json=lambda: {'choices': [{'message': {'content': 'OK'}}]})

    monkeypatch.setattr(requests, 'post', fake_post)
    test_res = client.post('/api/ai-config/test', json={'provider': 'openai', 'model': 'gpt-4o'})
    assert test_res.status_code == 200, test_res.text
    _assert_secret_absent(secret, test_res.text, dict(test_res.headers))
    assert test_res.json()['ok'] is True
    assert captured_auth[0] == ('https://openrouter.ai/api/v1/chat/completions', f'Bearer {secret}')

    # GET /api/ai-config never returns plaintext key
    get_res = client.get('/api/ai-config')
    assert get_res.status_code == 200
    _assert_secret_absent(secret, get_res.text, dict(get_res.headers))

    # DELETE /api/ai-config/keys/{provider} removes saved key and validates provider
    assert client.delete('/api/ai-config/keys/ollama').status_code == 422
    del_res = client.delete('/api/ai-config/keys/openai')
    assert del_res.status_code == 200, del_res.text
    del_json = del_res.json()
    assert del_json['ok'] is True
    assert del_json['providers']['openai']['has_key'] is False
    assert del_json['providers']['openai']['key_source'] == 'none'
    assert ai_config.resolve_runtime_config()['providers']['openai']['api_key'] == ''


# ---------------------------------------------------------------------------
# 6. Regression tests for Fixes #2 & #3
# ---------------------------------------------------------------------------


def test_ollama_helpers_and_routes_forward_custom_config_path(api, tmp_path, monkeypatch):
    client, store, _ = api
    login(api)

    # Keep global ai_config.CONFIG_PATH pointing elsewhere with different host/model
    elsewhere = tmp_path / 'elsewhere' / 'ai_config.json'
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', elsewhere)
    ai_config.update_config({'provider': 'ollama', 'host': 'http://127.0.0.1:11434', 'model': 'gemma4:12b'}, elsewhere)

    custom_path = tmp_path / 'custom' / 'ai_config.json'
    ai_config.update_config({'provider': 'ollama', 'host': 'http://127.0.0.1:11435', 'model': 'qwen2.5:7b'}, custom_path)

    assert ship_ai._ollama_url(custom_path) == 'http://127.0.0.1:11435'

    get_urls = []
    post_calls = []

    def fake_get(url, timeout=None):
        get_urls.append(url)
        return SimpleNamespace(
            status_code=200,
            json=lambda: {'models': [{'name': 'llama3.2:latest'}, {'name': 'qwen2.5:7b'}]},
        )

    def fake_post(url, json=None, timeout=None):
        post_calls.append((url, dict(json or {})))
        return SimpleNamespace(status_code=200, json=lambda: {'message': {'content': 'OK'}})

    monkeypatch.setattr(requests, 'get', fake_get)
    monkeypatch.setattr(requests, 'post', fake_post)

    assert ship_ai._ollama_models(custom_path) == ['llama3.2:latest', 'qwen2.5:7b']
    assert get_urls[-1] == 'http://127.0.0.1:11435/api/tags'
    assert ship_ai._pick_ollama_model(['llama3.2:latest', 'qwen2.5:7b'], custom_path) == 'qwen2.5:7b'

    st = ship_ai.ai_status(custom_path)
    assert st['ready'] is True
    assert st['provider'] == 'ollama'
    assert st['model'] == 'qwen2.5:7b'
    assert get_urls[-1] == 'http://127.0.0.1:11435/api/tags'

    conn = ship_ai.test_ai_connection({'provider': 'ollama'}, custom_path)
    assert conn['ok'] is True
    assert conn['provider'] == 'ollama'
    assert conn['model'] == 'qwen2.5:7b'
    assert get_urls[-1] == 'http://127.0.0.1:11435/api/tags'
    assert post_calls[-1][0] == 'http://127.0.0.1:11435/api/chat'
    assert post_calls[-1][1]['model'] == 'qwen2.5:7b'

    # Route forwarding: store.directory differs from ai_config.CONFIG_PATH (`elsewhere`)
    expected_store_cfg = Path(store.directory) / 'ai_config.json'
    seen_paths = []

    def spy_ollama_models(config_path=None):
        seen_paths.append(config_path)
        return ['qwen2.5:7b']

    monkeypatch.setattr(ship_ai, '_ollama_models', spy_ollama_models)

    put_res = client.put('/api/ai-config', json={
        'provider': 'ollama',
        'host': 'http://127.0.0.1:11435',
        'model': 'qwen2.5:7b',
    })
    assert put_res.status_code == 200, put_res.text
    assert seen_paths[-1] == expected_store_cfg
    assert put_res.json()['providers']['ollama']['host'] == 'http://127.0.0.1:11435'
    assert put_res.json()['providers']['ollama']['model'] == 'qwen2.5:7b'
    assert put_res.json()['active']['model'] == 'qwen2.5:7b'

    get_res = client.get('/api/ai-config')
    assert get_res.status_code == 200, get_res.text
    assert seen_paths[-1] == expected_store_cfg
    assert get_res.json()['providers']['ollama']['host'] == 'http://127.0.0.1:11435'
    assert get_res.json()['providers']['ollama']['model'] == 'qwen2.5:7b'

    del_res = client.delete('/api/ai-config/keys/openai')
    assert del_res.status_code == 200, del_res.text
    assert seen_paths[-1] == expected_store_cfg

    # Verify global `elsewhere` config was not overwritten by store routes
    assert ai_config.load_raw_config(elsewhere)['providers']['ollama']['model'] == 'gemma4:12b'

    # Zero-arg _ollama_models monkeypatch backward compatibility across ai_status and routes
    monkeypatch.setattr(ship_ai, '_ollama_models', lambda: ['qwen2.5:7b'])
    assert ship_ai.ai_status(custom_path)['model'] == 'qwen2.5:7b'
    assert client.get('/api/ai-config').status_code == 200
    assert client.put('/api/ai-config', json={'provider': 'ollama', 'model': 'qwen2.5:7b'}).status_code == 200
    assert client.delete('/api/ai-config/keys/openai').status_code == 200


def test_public_config_ollama_detected_models_and_unset_model(monkeypatch):
    pub_empty = ai_config.get_public_config(ollama_models=[])
    assert pub_empty['providers']['ollama']['detected_models'] == []
    assert pub_empty['providers']['ollama']['model'] == ''
    assert 'gemma4:12b' in pub_empty['providers']['ollama']['suggested_models']

    pub_live = ai_config.get_public_config(
        ollama_models=['nomic-embed-text:latest', ' qwen2.5:7b ', 'qwen2.5:7b'],
    )
    assert pub_live['providers']['ollama']['detected_models'] == ['qwen2.5:7b']
    assert pub_live['providers']['ollama']['model'] == ''

    ai_config.update_config({'provider': 'ollama', 'model': 'qwen2.5:7b'})
    pub_set = ai_config.get_public_config(ollama_models=['qwen2.5:7b'])
    assert pub_set['providers']['ollama']['detected_models'] == ['qwen2.5:7b']
    assert pub_set['providers']['ollama']['model'] == 'qwen2.5:7b'

    # Reset to unset model and verify test_ai_connection auto-picks from live /api/tags
    ai_config.update_config({'provider': 'ollama', 'model': ''})
    posted_models = []
    monkeypatch.setattr(
        requests,
        'get',
        lambda url, timeout=None: SimpleNamespace(
            status_code=200,
            json=lambda: {'models': [{'name': 'nomic-embed-text:latest'}, {'name': 'qwen2.5:7b'}]},
        ),
    )

    def fake_post(url, json=None, timeout=None):
        posted_models.append(json['model'])
        return SimpleNamespace(status_code=200, json=lambda: {'message': {'content': 'OK'}})

    monkeypatch.setattr(requests, 'post', fake_post)
    res = ship_ai.test_ai_connection({'provider': 'ollama', 'model': ''})
    assert res['ok'] is True
    assert res['provider'] == 'ollama'
    assert res['model'] == 'qwen2.5:7b'
    assert posted_models == ['qwen2.5:7b']


def test_ai_config_routes_query_ollama_once_and_ship_routes_forward_config_path(api, tmp_path, monkeypatch):
    client, store, _ = api
    login(api)

    elsewhere = tmp_path / 'elsewhere' / 'ai_config.json'
    monkeypatch.setattr(ai_config, 'CONFIG_PATH', elsewhere)
    ai_config.update_config({'provider': 'ollama', 'host': 'http://127.0.0.1:11434', 'model': 'gemma4:12b'}, elsewhere)

    expected_store_cfg = Path(store.directory) / 'ai_config.json'
    ai_config.update_config({'provider': 'openai', 'model': 'deepseek-chat', 'api_key': 'sk-store-only-4321'}, expected_store_cfg)

    seen_paths = []

    def spy_ollama_models(config_path=None):
        seen_paths.append(config_path)
        return ['qwen2.5:7b']

    monkeypatch.setattr(ship_ai, '_ollama_models', spy_ollama_models)

    # Each /api/ai-config* route must call /api/tags exactly once (not twice via ai_status)
    for call_fn in (
        lambda: client.get('/api/ai-config'),
        lambda: client.put('/api/ai-config', json={'provider': 'openai', 'model': 'deepseek-chat'}),
        lambda: client.delete('/api/ai-config/keys/gemini'),
    ):
        seen_paths.clear()
        res = call_fn()
        assert res.status_code == 200, res.text
        assert seen_paths == [expected_store_cfg]

    # /api/ship-models/ai-status must read from store's ai_config.json (not `elsewhere`)
    seen_paths.clear()
    st_res = client.get('/api/ship-models/ai-status')
    assert st_res.status_code == 200, st_res.text
    assert seen_paths == [expected_store_cfg]
    assert st_res.json()['provider'] == 'openai'
    assert st_res.json()['model'] == 'deepseek-chat'

    # /api/ship-models/ai-spec must also read from store's ai_config.json
    posted_headers = []

    def fake_openai_post(url, headers=None, json=None, timeout=None, allow_redirects=None):
        posted_headers.append(headers['Authorization'])
        spec = {
            'name': 'Tàu Test 3D',
            'vessel_type': 'Supramax',
            'dwt': 58000,
            'loa_m': 190.0,
            'beam_m': 32.2,
            'depth_m': 18.5,
            'draft_m': 12.8,
            'hold_count': 5,
            'crane_count': 4,
            'colors': {
                'antifouling': [0.54, 0.14, 0.10],
                'hull_upper': [0.09, 0.14, 0.22],
                'deck': [0.22, 0.42, 0.30],
                'hatch': [0.66, 0.20, 0.15],
                'funnel': [0.12, 0.32, 0.58],
            },
        }
        return SimpleNamespace(
            status_code=200,
            json=lambda: {'choices': [{'message': {'content': json_mod.dumps(spec)}}]},
        )

    json_mod = json
    monkeypatch.setattr(requests, 'post', fake_openai_post)
    spec_res = client.post('/api/ship-models/ai-spec', json={'prompt': 'Supramax 58000 DWT', 'build': False})
    assert spec_res.status_code == 200, spec_res.text
    assert spec_res.json()['provider'] == 'openai'
    assert spec_res.json()['model'] == 'deepseek-chat'
    assert posted_headers == ['Bearer sk-store-only-4321']


def test_anthropic_error_classification_and_haiku_no_fallbacks(monkeypatch):
    seen_kwargs = []

    class FakeAuthError(Exception):
        pass

    class FakePermError(Exception):
        pass

    class FakeNotFoundError(Exception):
        pass

    class FakeBadRequestError(Exception):
        pass

    class FakeRateError(Exception):
        pass

    class FakeTimeoutError(Exception):
        pass

    class FakeAPIError(Exception):
        pass

    behavior = {'exc': None}

    class FakeAnthropicClient:
        def __init__(self, timeout=None, api_key=None):
            self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            seen_kwargs.append(kwargs)
            if behavior['exc'] is not None:
                raise behavior['exc']
            return SimpleNamespace(stop_reason='end_turn', content=[SimpleNamespace(type='text', text='OK')])

    fake_mod = SimpleNamespace(
        Anthropic=FakeAnthropicClient,
        AuthenticationError=FakeAuthError,
        PermissionDeniedError=FakePermError,
        NotFoundError=FakeNotFoundError,
        BadRequestError=FakeBadRequestError,
        RateLimitError=FakeRateError,
        APITimeoutError=FakeTimeoutError,
        APIError=FakeAPIError,
    )
    monkeypatch.setitem(sys.modules, 'anthropic', fake_mod)

    # Haiku must omit fallbacks='default' and server-side-fallback beta
    assert ship_ai._call_anthropic_text('sys', 'usr', 'claude-haiku-5-5', api_key='sk-ant-test-1234') == 'OK'
    assert 'fallbacks' not in seen_kwargs[-1]
    assert 'betas' not in seen_kwargs[-1]

    # Opus keeps fallbacks='default'
    assert ship_ai._call_anthropic_text('sys', 'usr', 'claude-opus-5-5', api_key='sk-ant-test-1234') == 'OK'
    assert seen_kwargs[-1]['fallbacks'] == 'default'

    # Distinct error classifications without leaking key
    for exc_obj, expected_status, expected_phrase in (
        (FakeNotFoundError('model not found sk-ant-test-1234'), 502, 'Không tìm thấy model Claude'),
        (FakeBadRequestError('bad param sk-ant-test-1234'), 422, 'không hợp lệ'),
        (FakePermError('forbidden sk-ant-test-1234'), 502, 'không đủ quyền'),
    ):
        behavior['exc'] = exc_obj
        with pytest.raises(ship_ai.HTTPException) as raised:
            ship_ai._call_anthropic_text('sys', 'usr', 'claude-haiku-5-5', api_key='sk-ant-test-1234')
        assert raised.value.status_code == expected_status
        assert expected_phrase in raised.value.detail
        assert 'sk-ant-test-1234' not in raised.value.detail


def test_ai_connection_empty_host_or_base_url_uses_defaults_not_saved(monkeypatch):
    # Save custom non-default host and base_url
    ai_config.update_config({'provider': 'ollama', 'host': 'http://127.0.0.1:11435', 'model': 'qwen2.5:7b'})
    ai_config.update_config({
        'provider': 'openai',
        'base_url': 'https://openrouter.ai/api/v1',
        'model': 'gpt-4o-mini',
        'api_key': 'sk-test-default-1234',
    })

    seen_get_urls = []
    seen_post_urls = []

    def fake_get(url, timeout=None):
        seen_get_urls.append(url)
        return SimpleNamespace(status_code=200, json=lambda: {'models': [{'name': 'qwen2.5:7b'}]})

    def fake_post(url, headers=None, json=None, timeout=None, allow_redirects=None):
        seen_post_urls.append(url)
        if url.endswith('/api/chat'):
            return SimpleNamespace(status_code=200, json=lambda: {'message': {'content': 'OK'}})
        return SimpleNamespace(status_code=200, json=lambda: {'choices': [{'message': {'content': 'OK'}}]})

    monkeypatch.setattr(requests, 'get', fake_get)
    monkeypatch.setattr(requests, 'post', fake_post)

    # Clearing host to '' must test default http://127.0.0.1:11434 (not saved 11435)
    res_ollama = ship_ai.test_ai_connection({'provider': 'ollama', 'host': '', 'model': 'qwen2.5:7b'})
    assert res_ollama['ok'] is True
    assert seen_get_urls[-1] == 'http://127.0.0.1:11434/api/tags'
    assert seen_post_urls[-1] == 'http://127.0.0.1:11434/api/chat'

    # Omitting host still uses saved 11435
    res_ollama_saved = ship_ai.test_ai_connection({'provider': 'ollama', 'model': 'qwen2.5:7b'})
    assert res_ollama_saved['ok'] is True
    assert seen_get_urls[-1] == 'http://127.0.0.1:11435/api/tags'

    # Clearing base_url to '' must test default https://api.openai.com/v1 (not saved openrouter)
    res_openai = ship_ai.test_ai_connection({'provider': 'openai', 'base_url': '', 'model': 'gpt-4o-mini'})
    assert res_openai['ok'] is True
    assert seen_post_urls[-1] == 'https://api.openai.com/v1/chat/completions'

    # Omitting base_url still uses saved openrouter
    res_openai_saved = ship_ai.test_ai_connection({'provider': 'openai', 'model': 'gpt-4o-mini'})
    assert res_openai_saved['ok'] is True
    assert seen_post_urls[-1] == 'https://openrouter.ai/api/v1/chat/completions'
