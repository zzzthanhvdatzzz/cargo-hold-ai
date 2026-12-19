"""Secure persistence, validation, masking, and resolution of AI settings."""
from __future__ import annotations

import importlib.util
import ipaddress
import json
import os
import secrets
import socket
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH: Path | None = None
_CONFIG_LOCK = threading.RLock()

VALID_PROVIDERS = ('auto', 'ollama', 'anthropic', 'gemini', 'openai')
CLOUD_PROVIDERS = ('anthropic', 'gemini', 'openai')
EMBEDDING_HINTS = ('embed', 'bge-', 'nomic-embed', 'mxbai-embed', 'minilm', 'rerank')
LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}

PROVIDER_DEFAULTS: dict[str, dict] = {
    'ollama': {
        'label': 'Ollama cục bộ',
        'default_host': 'http://127.0.0.1:11434',
        'default_model': 'gemma4:12b',
        'suggested_models': ['gemma4:12b'],
        'requires_key': False,
    },
    'anthropic': {
        'label': 'Claude API',
        'env_key': 'ANTHROPIC_API_KEY',
        'env_model': 'CLAUDE_SHIP_MODEL',
        'default_model': 'claude-opus-5-5',
        'suggested_models': ['claude-opus-5-5', 'claude-sonnet-5-5', 'claude-haiku-5-5'],
        'requires_key': True,
    },
    'gemini': {
        'label': 'Gemini API',
        'env_key': 'GEMINI_API_KEY',
        'env_model': 'GEMINI_SHIP_MODEL',
        'default_model': 'gemini-2.5-flash',
        'suggested_models': ['gemini-2.5-flash', 'gemini-2.5-pro'],
        'requires_key': True,
    },
    'openai': {
        'label': 'OpenAI / Tương thích OpenAI',
        'env_key': 'OPENAI_API_KEY',
        'env_model': 'OPENAI_SHIP_MODEL',
        'env_base_url': 'OPENAI_BASE_URL',
        'default_base_url': 'https://api.openai.com/v1',
        'default_model': 'gpt-4o-mini',
        'suggested_models': ['gpt-4o-mini', 'gpt-4o', 'deepseek-chat', 'openai/gpt-4o-mini'],
        'requires_key': True,
    },
}


def default_config_path() -> Path:
    if CONFIG_PATH is not None:
        return Path(CONFIG_PATH)
    for mod_name in ('server', '__main__'):
        mod = sys.modules.get(mod_name)
        store = getattr(mod, '_store', None) if mod is not None else None
        if store is not None and getattr(store, 'directory', None):
            return Path(store.directory) / 'ai_config.json'
    return APP_DIR / '.cargo_private' / 'ai_config.json'


def load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv
        env_path = APP_DIR / '.env'
        if env_path.is_file():
            load_dotenv(env_path, override=False)
    except ImportError:
        pass


def _has_package(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _validate_model(raw: str | None) -> str:
    if raw is None:
        return ''
    if not isinstance(raw, str) or _has_control_chars(raw):
        raise HTTPException(422, 'Tên model không hợp lệ')
    cleaned = raw.strip()
    if len(cleaned) > 160:
        raise HTTPException(422, 'Tên model không hợp lệ')
    return cleaned


def _validate_api_key(raw: str | None) -> str:
    if raw is None:
        return ''
    if not isinstance(raw, str) or _has_control_chars(raw):
        raise HTTPException(422, 'API key không hợp lệ')
    cleaned = raw.strip()
    if len(cleaned) > 512:
        raise HTTPException(422, 'API key không hợp lệ')
    return cleaned


def validate_ollama_host(raw: str | None) -> str:
    if raw is None:
        return PROVIDER_DEFAULTS['ollama']['default_host']
    if not isinstance(raw, str) or _has_control_chars(raw):
        raise HTTPException(400, 'OLLAMA_HOST chỉ được phép trỏ tới địa chỉ cục bộ (127.0.0.1 / localhost)')
    cleaned = raw.strip().rstrip('/')
    if not cleaned:
        return PROVIDER_DEFAULTS['ollama']['default_host']
    if len(cleaned) > 256:
        raise HTTPException(400, 'OLLAMA_HOST chỉ được phép trỏ tới địa chỉ cục bộ (127.0.0.1 / localhost)')
    if '://' not in cleaned:
        cleaned = 'http://' + cleaned
    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        raise HTTPException(400, 'OLLAMA_HOST chỉ được phép trỏ tới địa chỉ cục bộ (127.0.0.1 / localhost)')
    hostname = (parsed.hostname or '').lower()
    if (
        parsed.scheme not in {'http', 'https'}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in {'', '/'}
        or hostname not in LOOPBACK_HOSTS
    ):
        raise HTTPException(400, 'OLLAMA_HOST chỉ được phép trỏ tới địa chỉ cục bộ (127.0.0.1 / localhost)')
    host_part = '[::1]' if hostname == '::1' else hostname
    netloc = f'{host_part}:{port}' if port is not None else host_part
    return f'{parsed.scheme}://{netloc}'


def validate_openai_base_url(raw: str | None) -> str:
    if raw is None:
        return ''
    if not isinstance(raw, str) or _has_control_chars(raw):
        raise HTTPException(422, 'base_url không hợp lệ')
    cleaned = raw.strip()
    if not cleaned:
        return ''
    if len(cleaned) > 512:
        raise HTTPException(422, 'base_url không hợp lệ')
    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        raise HTTPException(422, 'base_url không hợp lệ')
    if parsed.scheme.lower() != 'https':
        raise HTTPException(422, 'base_url phải bắt đầu bằng https://')
    if parsed.username is not None or parsed.password is not None:
        raise HTTPException(422, 'base_url không được chứa thông tin đăng nhập')
    if parsed.query or parsed.fragment:
        raise HTTPException(422, 'base_url không được chứa tham số truy vấn hoặc fragment')
    host = (parsed.hostname or '').strip().lower().rstrip('.')
    if not host:
        raise HTTPException(422, 'base_url thiếu tên miền hợp lệ')
    if host == 'localhost' or host.endswith('.localhost') or host.endswith('.local') or host.endswith('.internal'):
        raise HTTPException(422, 'base_url không được trỏ tới địa chỉ cục bộ hoặc nội bộ')
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is None:
        try:
            packed = socket.inet_aton(host)
            ip = ipaddress.ip_address(socket.inet_ntoa(packed))
        except OSError:
            ip = None
    if ip is not None:
        mapped = getattr(ip, 'ipv4_mapped', None)
        checks = [ip] + ([mapped] if mapped is not None else [])
        for candidate in checks:
            if (
                candidate.is_private
                or candidate.is_loopback
                or candidate.is_link_local
                or candidate.is_multicast
                or candidate.is_reserved
                or candidate.is_unspecified
            ):
                raise HTTPException(422, 'base_url không được trỏ tới địa chỉ IP nội bộ hoặc riêng tư')
    elif '.' not in host or any(not label for label in host.split('.')):
        raise HTTPException(422, 'base_url thiếu tên miền hợp lệ')
    netloc_host = f'[{host}]' if ':' in host else host
    netloc = f'{netloc_host}:{port}' if port is not None else netloc_host
    path = parsed.path.rstrip('/')
    return f'https://{netloc}{path}'


def mask_api_key(key: str | None) -> str:
    cleaned = (key or '').strip()
    if not cleaned:
        return ''
    if len(cleaned) <= 6:
        return '*' * len(cleaned)
    head = cleaned[:8]
    if '-' in head:
        prefix = cleaned[:head.index('-') + 1]
        return f'{prefix}...{cleaned[-4:]}'
    return f'...{cleaned[-4:]}'


def _empty_config() -> dict:
    return {
        'version': 1,
        'provider': 'auto',
        'providers': {
            'ollama': {'host': '', 'model': ''},
            'anthropic': {'model': '', 'api_key': ''},
            'gemini': {'model': '', 'api_key': ''},
            'openai': {'model': '', 'base_url': '', 'api_key': ''},
        },
        'updated_at': '',
    }


def _normalize_loaded_config(raw: object) -> dict:
    cfg = _empty_config()
    if not isinstance(raw, dict):
        return cfg
    prov = raw.get('provider')
    if isinstance(prov, str) and prov.strip().lower() in VALID_PROVIDERS:
        cfg['provider'] = prov.strip().lower()
    raw_providers = raw.get('providers')
    if isinstance(raw_providers, dict):
        for p in ('ollama', 'anthropic', 'gemini', 'openai'):
            item = raw_providers.get(p)
            if not isinstance(item, dict):
                continue
            target = cfg['providers'][p]
            for field in target:
                val = item.get(field)
                if isinstance(val, str):
                    target[field] = val.strip()
    updated_at = raw.get('updated_at')
    if isinstance(updated_at, str):
        cfg['updated_at'] = updated_at
    return cfg


def load_raw_config(config_path: Path | None = None) -> dict:
    with _CONFIG_LOCK:
        target = Path(config_path) if config_path is not None else default_config_path()
        if not target.is_file():
            return _empty_config()
        try:
            parsed = json.loads(target.read_text(encoding='utf-8'))
        except (OSError, ValueError, UnicodeDecodeError):
            return _empty_config()
        return _normalize_loaded_config(parsed)


def save_raw_config(data: dict, config_path: Path | None = None) -> dict:
    with _CONFIG_LOCK:
        target = Path(config_path) if config_path is not None else default_config_path()
        normalized = _normalize_loaded_config(data)
        if not normalized['updated_at']:
            normalized['updated_at'] = datetime.now(timezone.utc).isoformat()
        parent = target.parent
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(parent, 0o700)
        tmp_path = parent / f'.{target.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp'
        content = json.dumps(normalized, ensure_ascii=False, indent=2) + '\n'
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as out:
                out.write(content)
                out.flush()
                os.fsync(out.fileno())
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                break
            except PermissionError:
                if attempt == 4:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass
                    raise
                time.sleep(0.015)
        os.chmod(target, 0o600)
        return normalized


def _has_explicit_provider(config_path: Path | None) -> bool:
    with _CONFIG_LOCK:
        target = Path(config_path) if config_path is not None else default_config_path()
        if not target.is_file():
            return False
        try:
            parsed = json.loads(target.read_text(encoding='utf-8'))
        except (OSError, ValueError, UnicodeDecodeError):
            return False
        return isinstance(parsed, dict) and isinstance(parsed.get('provider'), str) and parsed['provider'].strip().lower() in VALID_PROVIDERS


def resolve_runtime_config(config_path: Path | None = None) -> dict:
    load_dotenv_if_present()
    with _CONFIG_LOCK:
        raw = load_raw_config(config_path)
        explicit_provider = _has_explicit_provider(config_path)
    if explicit_provider:
        provider = raw['provider']
    else:
        env_prov = (os.getenv('SHIP_AI_PROVIDER') or '').strip().lower()
        provider = env_prov if env_prov in VALID_PROVIDERS else 'auto'

    saved = raw['providers']

    ollama_saved_host = saved['ollama']['host']
    ollama_env_host = (os.getenv('OLLAMA_HOST') or '').strip()
    ollama_saved_model = saved['ollama']['model']
    ollama_env_model = (os.getenv('OLLAMA_MODEL') or '').strip()

    providers: dict[str, dict] = {
        'ollama': {
            'host': ollama_saved_host or ollama_env_host or PROVIDER_DEFAULTS['ollama']['default_host'],
            'model': ollama_saved_model or ollama_env_model or PROVIDER_DEFAULTS['ollama']['default_model'],
            'configured_model': ollama_saved_model or ollama_env_model,
            'api_key': '',
            'key_source': 'none',
        }
    }

    for p in CLOUD_PROVIDERS:
        meta = PROVIDER_DEFAULTS[p]
        saved_key = saved[p]['api_key']
        env_key = (os.getenv(meta['env_key']) or '').strip()
        if saved_key:
            key = saved_key
            key_source = 'saved'
        elif env_key:
            key = env_key
            key_source = 'env'
        else:
            key = ''
            key_source = 'none'
        saved_model = saved[p]['model']
        env_model = (os.getenv(meta['env_model']) or '').strip()
        entry = {
            'model': saved_model or env_model or meta['default_model'],
            'api_key': key,
            'key_source': key_source,
        }
        if p == 'openai':
            saved_base = saved['openai']['base_url']
            env_base = (os.getenv(meta['env_base_url']) or '').strip()
            entry['base_url'] = saved_base or env_base or meta['default_base_url']
        providers[p] = entry

    return {
        'provider': provider,
        'providers': providers,
        'updated_at': raw['updated_at'],
    }


def get_public_config(ollama_models: list[str] | None = None, config_path: Path | None = None) -> dict:
    runtime = resolve_runtime_config(config_path)
    providers_out: dict[str, dict] = {}

    clean_ollama: list[str] = []
    for raw_name in ollama_models or []:
        if not isinstance(raw_name, str):
            continue
        cleaned = raw_name.strip()
        if not cleaned or any(h in cleaned.lower() for h in EMBEDDING_HINTS):
            continue
        if cleaned not in clean_ollama:
            clean_ollama.append(cleaned)

    ollama_rt = runtime['providers']['ollama']
    ollama_configured = ollama_rt['configured_model']
    ollama_suggested: list[str] = []
    candidates = [*clean_ollama, *PROVIDER_DEFAULTS['ollama']['suggested_models']]
    if ollama_configured:
        candidates.append(ollama_configured)
    for candidate in candidates:
        if candidate not in ollama_suggested:
            ollama_suggested.append(candidate)

    providers_out['ollama'] = {
        'label': PROVIDER_DEFAULTS['ollama']['label'],
        'model': ollama_configured,
        'default_model': PROVIDER_DEFAULTS['ollama']['default_model'],
        'detected_models': clean_ollama,
        'suggested_models': ollama_suggested,
        'host': ollama_rt['host'],
        'has_key': False,
        'key_masked': '',
        'key_source': 'none',
        'requires_key': False,
        'package_installed': True,
    }

    pkg_map = {
        'anthropic': _has_package('anthropic'),
        'gemini': _has_package('google.genai'),
        'openai': True,
    }
    for p in CLOUD_PROVIDERS:
        meta = PROVIDER_DEFAULTS[p]
        rt = runtime['providers'][p]
        suggested = list(meta['suggested_models'])
        if rt['model'] and rt['model'] not in suggested:
            suggested.insert(0, rt['model'])
        item = {
            'label': meta['label'],
            'model': rt['model'],
            'default_model': meta['default_model'],
            'suggested_models': suggested,
            'has_key': bool(rt['api_key']),
            'key_masked': mask_api_key(rt['api_key']),
            'key_source': rt['key_source'],
            'requires_key': True,
            'package_installed': pkg_map[p],
        }
        if p == 'openai':
            item['base_url'] = rt['base_url']
        providers_out[p] = item

    return {
        'provider': runtime['provider'],
        'providers': providers_out,
        'updated_at': runtime['updated_at'],
    }


def update_config(payload: dict, config_path: Path | None = None) -> dict:
    if not isinstance(payload, dict):
        raise HTTPException(422, 'Dữ liệu cấu hình AI không hợp lệ')
    allowed = {'provider', 'model', 'api_key', 'base_url', 'host', 'clear_key'}
    if set(payload) - allowed:
        raise HTTPException(422, 'Trường dữ liệu cấu hình AI không hợp lệ')

    provider_raw = payload.get('provider')
    if not isinstance(provider_raw, str) or _has_control_chars(provider_raw) or provider_raw.strip().lower() not in VALID_PROVIDERS:
        raise HTTPException(422, 'Nhà cung cấp AI không hợp lệ')
    provider = provider_raw.strip().lower()

    clear_key = payload.get('clear_key', False)
    if not isinstance(clear_key, bool):
        raise HTTPException(422, 'clear_key phải là kiểu boolean')

    with _CONFIG_LOCK:
        raw = load_raw_config(config_path)
        raw['provider'] = provider

        if provider != 'auto':
            entry = raw['providers'][provider]
            if 'model' in payload and payload['model'] is not None:
                entry['model'] = _validate_model(payload['model'])
            if provider == 'ollama' and 'host' in payload and payload['host'] is not None:
                host_raw = payload['host']
                if not isinstance(host_raw, str) or _has_control_chars(host_raw):
                    raise HTTPException(422, 'host không hợp lệ')
                entry['host'] = '' if not host_raw.strip() else validate_ollama_host(host_raw)
            if provider == 'openai' and 'base_url' in payload and payload['base_url'] is not None:
                entry['base_url'] = validate_openai_base_url(payload['base_url'])
            if provider in CLOUD_PROVIDERS:
                if clear_key:
                    entry['api_key'] = ''
                elif 'api_key' in payload and payload['api_key'] is not None:
                    validated_key = _validate_api_key(payload['api_key'])
                    if validated_key:
                        entry['api_key'] = validated_key

        raw['updated_at'] = datetime.now(timezone.utc).isoformat()
        save_raw_config(raw, config_path)
        return get_public_config(config_path=config_path)


def delete_provider_key(provider: str, config_path: Path | None = None) -> dict:
    prov = provider.strip().lower() if isinstance(provider, str) else ''
    if prov not in CLOUD_PROVIDERS:
        raise HTTPException(422, 'Nhà cung cấp không hỗ trợ xóa API key')
    with _CONFIG_LOCK:
        raw = load_raw_config(config_path)
        raw['providers'][prov]['api_key'] = ''
        raw['updated_at'] = datetime.now(timezone.utc).isoformat()
        save_raw_config(raw, config_path)
        return get_public_config(config_path=config_path)
