"""LLM integration for generating parametric 3D ship specifications.

Supports local Ollama (default when running, zero API key required) plus optional
Cloud APIs configured via `.cargo_private/ai_config.json`, environment variables, or `.env`:
  - SHIP_AI_PROVIDER: auto | ollama | anthropic | gemini | openai
  - OLLAMA_HOST: loopback URL only (default http://127.0.0.1:11434)
  - OLLAMA_MODEL: preferred Ollama chat model (default gemma4:12b)
  - ANTHROPIC_API_KEY / CLAUDE_SHIP_MODEL (default claude-opus-5-5)
  - GEMINI_API_KEY / GEMINI_SHIP_MODEL (default gemini-2.5-flash)
  - OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_SHIP_MODEL (default gpt-4o-mini)
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
import re
from pathlib import Path

import requests
from fastapi import HTTPException

import ai_config
import ship_importer

APP_DIR = Path(__file__).resolve().parent
EMBEDDING_HINTS = ai_config.EMBEDDING_HINTS
LOOPBACK_HOSTS = ai_config.LOOPBACK_HOSTS

SYSTEM_PROMPT = (
    'Bạn là kỹ sư thiết kế tàu thủy chuyên nghiệp. Nhiệm vụ: dựa vào tên hoặc mô tả tàu '
    'của người dùng, trả về ĐÚNG 1 đối tượng JSON hợp lệ mô tả thông số kích thước thực tế '
    'của tàu hàng rời / tàu hàng tổng hợp để hệ thống dựng mô hình 3D.\n'
    'Quy tắc bắt buộc:\n'
    '- Chỉ trả về JSON khớp schema, không giải thích thêm.\n'
    '- Đơn vị kích thước là mét: loa_m trong [40, 450], beam_m trong [8, 80], '
    'depth_m trong [4, 40], draft_m nhỏ hơn depth_m ít nhất 1.0 m.\n'
    '- hold_count là số nguyên từ 1 đến 15; crane_count từ 0 đến 10 (0 nếu tàu không cẩu / gearless, '
    'ví dụ Panamax/Capesize; 2–4 nếu tàu có cẩu như Coaster/Handysize/Supramax).\n'
    '- Màu sắc colors dùng mảng 3 số RGB chuẩn hóa trong [0.0, 1.0]. Nếu người dùng không yêu cầu màu riêng, dùng bảng màu hàng hải chuẩn: '
    'antifouling đỏ gạch [0.54, 0.14, 0.10], hull_upper xanh đen [0.09, 0.14, 0.22], deck đỏ oxit hoặc xanh đậm [0.22, 0.42, 0.30], '
    'hatch đỏ nâu [0.66, 0.20, 0.15], funnel xanh/đỏ [0.12, 0.32, 0.58].\n'
    '- Tên (name) và loại tàu (vessel_type) viết bằng tiếng Việt rõ ràng.'
)

SHIP_SPEC_SCHEMA = {
    'type': 'object',
    'properties': {
        'name': {'type': 'string'},
        'vessel_type': {'type': 'string'},
        'dwt': {'type': 'integer'},
        'loa_m': {'type': 'number'},
        'beam_m': {'type': 'number'},
        'depth_m': {'type': 'number'},
        'draft_m': {'type': 'number'},
        'hold_count': {'type': 'integer'},
        'crane_count': {'type': 'integer'},
        'colors': {
            'type': 'object',
            'properties': {
                'antifouling': {'type': 'array', 'items': {'type': 'number'}},
                'hull_upper': {'type': 'array', 'items': {'type': 'number'}},
                'deck': {'type': 'array', 'items': {'type': 'number'}},
                'hatch': {'type': 'array', 'items': {'type': 'number'}},
                'funnel': {'type': 'array', 'items': {'type': 'number'}},
            },
            'required': ['antifouling', 'hull_upper', 'deck', 'hatch', 'funnel'],
            'additionalProperties': False,
        },
    },
    'required': [
        'name', 'vessel_type', 'dwt', 'loa_m', 'beam_m', 'depth_m', 'draft_m',
        'hold_count', 'crane_count', 'colors',
    ],
    'additionalProperties': False,
}


def _load_env() -> None:
    ai_config.load_dotenv_if_present()


def _ollama_url(config_path: Path | None = None) -> str:
    host = ai_config.resolve_runtime_config(config_path)['providers']['ollama']['host']
    return ai_config.validate_ollama_host(host)


def _ollama_models(config_path: Path | None = None) -> list[str]:
    try:
        url = _ollama_url(config_path=config_path)
        resp = requests.get(f'{url}/api/tags', timeout=2.0)
        if resp.status_code != 200:
            return []
        models = [m.get('name', '') for m in resp.json().get('models', []) if m.get('name')]
        return [m for m in models if not any(h in m.lower() for h in EMBEDDING_HINTS)]
    except Exception:
        return []


def _call_ollama_models(config_path: Path | None = None) -> list[str]:
    try:
        params = list(inspect.signature(_ollama_models).parameters.values())
    except (TypeError, ValueError):
        return _ollama_models()
    if not params:
        return _ollama_models()
    if any(
        p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        )
        for p in params
    ):
        return _ollama_models(config_path)
    return _ollama_models(config_path=config_path)


def _pick_ollama_model(models: list[str], config_path: Path | None = None) -> str:
    preferred = (ai_config.resolve_runtime_config(config_path)['providers']['ollama'].get('configured_model') or '').strip()
    if preferred and preferred in models:
        return preferred
    for hint in ('gemma4', 'qwen', 'llama3', 'gemma', 'mistral'):
        for m in models:
            if hint in m.lower():
                return m
    return models[0] if models else (preferred or 'gemma4:12b')


def _has_package(name: str) -> bool:
    return ai_config._has_package(name)


def _extract_json_object(text: str) -> dict:
    cleaned = (text or '').strip()
    cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s*```$', '', cleaned).strip()
    try:
        data = json.loads(cleaned)
    except ValueError:
        match = re.search(r'\{[\s\S]*\}', cleaned)
        if not match:
            raise HTTPException(502, 'AI không trả về dữ liệu JSON hợp lệ')
        try:
            data = json.loads(match.group(0))
        except ValueError:
            raise HTTPException(502, 'AI trả về JSON không đúng cú pháp')
    if not isinstance(data, dict):
        raise HTTPException(502, 'AI phải trả về một đối tượng JSON thông số tàu')
    return data


def _clamp_llm_spec(raw: dict) -> dict:
    """Fix minor LLM out-of-range hiccups before strict normalization."""
    out = dict(raw)
    depth = out.get('depth_m')
    draft = out.get('draft_m')
    if isinstance(depth, (int, float)) and isinstance(draft, (int, float)) and draft >= depth - 0.5:
        out['draft_m'] = round(max(1.5, float(depth) * 0.7), 2)
    if isinstance(out.get('hold_count'), float):
        out['hold_count'] = int(round(out['hold_count']))
    if isinstance(out.get('crane_count'), float):
        out['crane_count'] = int(round(out['crane_count']))
    if isinstance(out.get('dwt'), float):
        out['dwt'] = int(round(out['dwt']))
    if isinstance(out.get('colors'), dict):
        fixed_colors = {}
        for k, rgb in out['colors'].items():
            if isinstance(rgb, list) and len(rgb) == 3 and all(isinstance(v, (int, float)) for v in rgb):
                # If an LLM outputs 0-255 RGB values, scale back into 0-1.
                scale = 255.0 if max(rgb) > 1.0 else 1.0
                fixed_colors[k] = [round(max(0.0, min(1.0, float(v) / scale)), 3) for v in rgb]
        out['colors'] = fixed_colors
    return out


def ai_status(config_path: Path | None = None, ollama_models: list[str] | None = None) -> dict:
    runtime = ai_config.resolve_runtime_config(config_path)
    mode = runtime['provider']
    cfg = runtime['providers']
    available: list[dict] = []

    if cfg['anthropic']['api_key'] and _has_package('anthropic'):
        available.append({
            'provider': 'anthropic',
            'model': cfg['anthropic']['model'],
            'label': 'Claude API',
        })
    if cfg['gemini']['api_key'] and _has_package('google.genai'):
        available.append({
            'provider': 'gemini',
            'model': cfg['gemini']['model'],
            'label': 'Gemini API',
        })
    if cfg['openai']['api_key']:
        available.append({
            'provider': 'openai',
            'model': cfg['openai']['model'],
            'label': 'OpenAI / Tương thích OpenAI',
        })
    if ollama_models is None:
        ollama_models = _call_ollama_models(config_path)
    if ollama_models:
        available.append({
            'provider': 'ollama',
            'model': _pick_ollama_model(ollama_models, config_path=config_path),
            'label': 'Ollama cục bộ',
        })

    selected = None
    if mode in {'anthropic', 'gemini', 'openai', 'ollama'}:
        selected = next((a for a in available if a['provider'] == mode), None)
    else:
        selected = available[0] if available else None

    if selected:
        return {
            'ready': True,
            'provider': selected['provider'],
            'model': selected['model'],
            'label': selected['label'],
            'available': available,
            'detail': f"{selected['label']} ({selected['model']})",
        }

    if mode == 'anthropic':
        if not _has_package('anthropic'):
            detail = 'Chưa cài gói anthropic (chạy: pip install anthropic)'
        else:
            detail = 'Chưa cấu hình ANTHROPIC_API_KEY trong Cấu hình AI hoặc .env'
    elif mode == 'gemini':
        if not _has_package('google.genai'):
            detail = 'Chưa cài gói google-genai (chạy: pip install google-genai)'
        else:
            detail = 'Chưa cấu hình GEMINI_API_KEY trong Cấu hình AI hoặc .env'
    elif mode == 'openai':
        detail = 'Chưa cấu hình API key OpenAI / tương thích trong Cấu hình AI hoặc .env'
    elif mode == 'ollama':
        detail = 'Chưa kết nối được Ollama cục bộ hoặc chưa có model phù hợp tại địa chỉ đã cấu hình'
    else:
        detail = 'Chưa kết nối AI (bật Ollama cục bộ hoặc cấu hình API key trong Cấu hình AI / .env)'

    return {
        'ready': False,
        'provider': mode,
        'model': '',
        'label': '',
        'available': available,
        'detail': detail,
    }


def _call_ollama_text(
    system_prompt: str,
    user_prompt: str,
    model: str,
    json_schema: dict | None = None,
    timeout: int = 120,
    config_path: Path | None = None,
) -> str:
    url = _ollama_url(config_path=config_path)
    payload: dict = {
        'model': model,
        'stream': False,
        'think': False,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ],
        'options': {'temperature': 0.2},
    }
    if json_schema is not None:
        payload['format'] = json_schema
    try:
        resp = requests.post(f'{url}/api/chat', json=payload, timeout=timeout)
        if resp.status_code == 400:
            payload.pop('think', None)
            resp = requests.post(f'{url}/api/chat', json=payload, timeout=timeout)
    except requests.Timeout:
        raise HTTPException(504, f'Ollama xử lý quá thời gian ({timeout} giây); hãy thử lại')
    except requests.RequestException:
        raise HTTPException(503, 'Không kết nối được Ollama tại 127.0.0.1:11434')
    if resp.status_code != 200:
        raise HTTPException(502, f'Ollama trả về lỗi HTTP {resp.status_code}')
    try:
        return (resp.json().get('message', {}).get('content', '') or '').strip()
    except ValueError:
        raise HTTPException(502, 'Phản hồi từ Ollama không hợp lệ')


def _call_anthropic_text(
    system_prompt: str,
    user_prompt: str,
    model: str,
    json_schema: dict | None = None,
    timeout: int = 60,
    api_key: str | None = None,
    config_path: Path | None = None,
) -> str:
    try:
        import anthropic
    except ImportError:
        raise HTTPException(503, 'Chưa cài gói anthropic (chạy: pip install anthropic)')
    client_kwargs: dict = {'timeout': float(timeout)}
    explicit_key = (api_key or '').strip()
    if explicit_key:
        client_kwargs['api_key'] = explicit_key
    else:
        rt = ai_config.resolve_runtime_config(config_path)['providers']['anthropic']
        if rt['key_source'] == 'saved' and rt['api_key']:
            client_kwargs['api_key'] = rt['api_key']
    client = anthropic.Anthropic(**client_kwargs)
    output_config: dict = {'effort': 'low'}
    if json_schema is not None:
        output_config['format'] = {'type': 'json_schema', 'schema': json_schema}
    req_kwargs: dict = {
        'model': model,
        'max_tokens': 4096,
        'thinking': {'type': 'adaptive'},
        'system': system_prompt,
        'messages': [{'role': 'user', 'content': user_prompt}],
        'output_config': output_config,
    }
    if model.strip().lower() != 'claude-haiku-5-5':
        req_kwargs['betas'] = ['server-side-fallback-2026-07-01']
        req_kwargs['fallbacks'] = 'default'
    not_found_err = getattr(anthropic, 'NotFoundError', ())
    bad_request_err = getattr(anthropic, 'BadRequestError', ())
    perm_denied_err = getattr(anthropic, 'PermissionDeniedError', ())
    try:
        response = client.beta.messages.create(**req_kwargs)
    except anthropic.AuthenticationError:
        raise HTTPException(502, 'ANTHROPIC_API_KEY không hợp lệ')
    except perm_denied_err:
        raise HTTPException(502, 'ANTHROPIC_API_KEY không đủ quyền truy cập Claude API')
    except not_found_err:
        raise HTTPException(502, f'Không tìm thấy model Claude "{model}"')
    except bad_request_err:
        raise HTTPException(422, f'Yêu cầu Claude API không hợp lệ (kiểm tra tên model "{model}" hoặc tham số)')
    except anthropic.RateLimitError:
        raise HTTPException(429, 'Claude API đang bị giới hạn tần suất; thử lại sau')
    except anthropic.APITimeoutError:
        raise HTTPException(504, 'Claude API phản hồi quá thời gian')
    except anthropic.APIError:
        raise HTTPException(502, 'Lỗi kết nối Claude API')
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(502, 'Lỗi kết nối Claude API')

    if response.stop_reason == 'refusal':
        raise HTTPException(422, 'Claude từ chối yêu cầu này; hãy mô tả rõ nội dung cần xử lý')
    return next((b.text for b in response.content if b.type == 'text'), '').strip()


def _call_gemini_text(
    system_prompt: str,
    user_prompt: str,
    model: str,
    json_schema: dict | None = None,
    timeout: int = 60,
    api_key: str | None = None,
    config_path: Path | None = None,
) -> str:
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise HTTPException(503, 'Chưa cài gói google-genai (chạy: pip install google-genai)')
    key = (
        (api_key or '').strip()
        or ai_config.resolve_runtime_config(config_path)['providers']['gemini']['api_key']
        or (os.getenv('GEMINI_API_KEY') or '').strip()
    )
    if not key:
        raise HTTPException(503, 'Chưa cấu hình GEMINI_API_KEY')
    client = genai.Client(api_key=key)
    cfg_kwargs: dict = {'temperature': 0.2}
    if json_schema is not None:
        cfg_kwargs['response_mime_type'] = 'application/json'
    if hasattr(types, 'HttpOptions'):
        cfg_kwargs['http_options'] = types.HttpOptions(timeout=int(timeout * 1000))
    try:
        response = client.models.generate_content(
            model=model,
            contents=f'{system_prompt}\n\n{user_prompt}',
            config=types.GenerateContentConfig(**cfg_kwargs),
        )
    except Exception as exc:
        code = getattr(exc, 'code', None) or getattr(exc, 'status_code', None)
        name = type(exc).__name__.lower()
        msg = str(exc).lower()
        if isinstance(exc, TimeoutError) or 'timeout' in name or 'timed out' in msg or code in {408, 504}:
            raise HTTPException(504, 'Gemini API phản hồi quá thời gian')
        if code in {401, 403}:
            raise HTTPException(502, 'GEMINI_API_KEY không hợp lệ hoặc không đủ quyền')
        if code == 404:
            raise HTTPException(502, f'Không tìm thấy model Gemini "{model}"')
        if code == 429:
            raise HTTPException(429, 'Gemini API đang bị giới hạn hạn mức; thử lại sau')
        raise HTTPException(502, 'Lỗi gọi Gemini API; kiểm tra GEMINI_API_KEY và kết nối mạng')
    return (getattr(response, 'text', '') or '').strip()


def _call_openai_text(
    system_prompt: str,
    user_prompt: str,
    model: str,
    json_schema: dict | None = None,
    timeout: int = 60,
    api_key: str | None = None,
    base_url: str | None = None,
    config_path: Path | None = None,
) -> str:
    runtime = ai_config.resolve_runtime_config(config_path)['providers']['openai']
    key = (api_key or '').strip() or runtime['api_key'] or (os.getenv('OPENAI_API_KEY') or '').strip()
    if not key:
        raise HTTPException(503, 'Chưa cấu hình API key OpenAI / dịch vụ tương thích')
    raw_base = (base_url or '').strip() or runtime['base_url'] or ai_config.PROVIDER_DEFAULTS['openai']['default_base_url']
    clean_base = ai_config.validate_openai_base_url(raw_base) or ai_config.PROVIDER_DEFAULTS['openai']['default_base_url']
    payload: dict = {
        'model': model,
        'temperature': 0.2,
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ],
    }
    if json_schema is not None:
        payload['response_format'] = {'type': 'json_object'}
    headers = {
        'Authorization': f'Bearer {key}',
        'Content-Type': 'application/json',
    }
    def _post_no_redirects(req_payload: dict):
        try:
            params = inspect.signature(requests.post).parameters.values()
            accepts_redirects = any(
                p.name == 'allow_redirects' or p.kind == inspect.Parameter.VAR_KEYWORD
                for p in params
            )
        except (TypeError, ValueError):
            accepts_redirects = True
        if accepts_redirects:
            return requests.post(
                f'{clean_base}/chat/completions',
                headers=headers,
                json=req_payload,
                timeout=timeout,
                allow_redirects=False,
            )
        return requests.post(
            f'{clean_base}/chat/completions',
            headers=headers,
            json=req_payload,
            timeout=timeout,
        )

    try:
        resp = _post_no_redirects(payload)
        if resp.status_code == 400 and 'response_format' in payload:
            payload.pop('response_format', None)
            resp = _post_no_redirects(payload)
    except requests.Timeout:
        raise HTTPException(504, f'OpenAI / dịch vụ tương thích xử lý quá thời gian ({timeout} giây)')
    except requests.RequestException:
        raise HTTPException(502, 'Không kết nối được tới dịch vụ OpenAI / tương thích OpenAI')

    if 300 <= resp.status_code < 400:
        raise HTTPException(502, 'Dịch vụ OpenAI / tương thích trả về chuyển hướng không hợp lệ')
    if resp.status_code in {401, 403}:
        raise HTTPException(502, 'API key OpenAI / dịch vụ tương thích không hợp lệ')
    if resp.status_code == 404:
        raise HTTPException(502, f'Không tìm thấy endpoint hoặc model OpenAI "{model}"')
    if resp.status_code == 429:
        raise HTTPException(429, 'OpenAI / dịch vụ tương thích đang bị giới hạn tần suất hoặc hết hạn mức')
    if resp.status_code != 200:
        raise HTTPException(502, f'OpenAI / dịch vụ tương thích trả về lỗi HTTP {resp.status_code}')

    try:
        data = resp.json()
        choices = data.get('choices') or []
        content = choices[0]['message']['content']
        if isinstance(content, list):
            return ''.join(part.get('text', '') for part in content if isinstance(part, dict)).strip()
        if isinstance(content, str):
            return content.strip()
        return ''
    except (ValueError, KeyError, IndexError, TypeError):
        raise HTTPException(502, 'Phản hồi từ OpenAI / dịch vụ tương thích không hợp lệ')


def _call_anthropic(prompt: str, model: str) -> dict:
    return _extract_json_object(
        _call_anthropic_text(SYSTEM_PROMPT, f'Tạo thông số JSON cho tàu: {prompt}', model, SHIP_SPEC_SCHEMA)
    )


def _call_text_llm_with_config(
    system_prompt: str,
    user_prompt: str,
    provider: str | None = None,
    model: str | None = None,
    json_schema: dict | None = None,
    timeout: int = 120,
    config_path: Path | None = None,
) -> dict:
    status = ai_status(config_path=config_path)
    chosen = None
    wanted = (provider or '').strip().lower()
    if wanted and wanted != 'auto':
        chosen = next((a for a in status['available'] if a['provider'] == wanted), None)
        if not chosen:
            raise HTTPException(503, f'Nguồn AI "{wanted}" chưa sẵn sàng trên máy chủ')
    elif status['ready']:
        chosen = {'provider': status['provider'], 'model': status['model'], 'label': status['label']}
    else:
        raise HTTPException(503, status['detail'])

    prov = chosen['provider']
    target_model = (model or '').strip() or chosen['model']
    if prov == 'ollama':
        text = _call_ollama_text(system_prompt, user_prompt, target_model, json_schema=json_schema, timeout=timeout, config_path=config_path)
    elif prov == 'anthropic':
        text = _call_anthropic_text(system_prompt, user_prompt, target_model, json_schema=json_schema, timeout=timeout, config_path=config_path)
    elif prov == 'gemini':
        text = _call_gemini_text(system_prompt, user_prompt, target_model, json_schema=json_schema, timeout=timeout, config_path=config_path)
    elif prov == 'openai':
        text = _call_openai_text(system_prompt, user_prompt, target_model, json_schema=json_schema, timeout=timeout, config_path=config_path)
    else:
        raise HTTPException(503, 'Nguồn AI không được hỗ trợ')

    if not text:
        raise HTTPException(502, 'AI trả về phản hồi rỗng')
    return {'provider': prov, 'label': chosen['label'], 'model': target_model, 'text': text}


def call_text_llm(
    system_prompt: str,
    user_prompt: str,
    provider: str | None = None,
    model: str | None = None,
    json_schema: dict | None = None,
    timeout: int = 120,
) -> dict:
    """Shared LLM entry point for all AI features (3D ship generator, report writer, etc.).

    Returns {'provider': str, 'label': str, 'model': str, 'text': str}.
    """
    return _call_text_llm_with_config(
        system_prompt,
        user_prompt,
        provider=provider,
        model=model,
        json_schema=json_schema,
        timeout=timeout,
    )


def test_ai_connection(payload: dict | None = None, config_path: Path | None = None) -> dict:
    data = payload if isinstance(payload, dict) else {}
    runtime = ai_config.resolve_runtime_config(config_path)

    raw_prov = data.get('provider')
    if raw_prov is not None and not isinstance(raw_prov, str):
        raise HTTPException(422, 'Nhà cung cấp AI không hợp lệ')
    prov = (raw_prov.strip().lower() if isinstance(raw_prov, str) and raw_prov.strip() else runtime['provider'])
    if prov not in ai_config.VALID_PROVIDERS:
        raise HTTPException(422, 'Nhà cung cấp AI không hợp lệ')

    auto_model = ''
    if prov == 'auto':
        status = ai_status(config_path=config_path)
        if not status['ready']:
            raise HTTPException(503, status['detail'])
        prov = status['provider']
        auto_model = status['model']

    if prov == 'ollama':
        if 'host' in data and data['host'] is not None:
            raw_host = data['host']
            if not isinstance(raw_host, str):
                raise HTTPException(422, 'host không hợp lệ')
            host_input = raw_host.strip() or ai_config.PROVIDER_DEFAULTS['ollama']['default_host']
        else:
            host_input = runtime['providers']['ollama']['host']
        url = ai_config.validate_ollama_host(host_input)
        try:
            tags_resp = requests.get(f'{url}/api/tags', timeout=3.0)
        except requests.Timeout:
            raise HTTPException(504, 'Ollama phản hồi quá thời gian khi kiểm tra danh sách model')
        except requests.RequestException:
            raise HTTPException(503, f'Không kết nối được Ollama tại {url}')
        if tags_resp.status_code != 200:
            raise HTTPException(502, f'Ollama trả về lỗi HTTP {tags_resp.status_code}')
        try:
            raw_models = [m.get('name', '') for m in tags_resp.json().get('models', []) if m.get('name')]
        except ValueError:
            raise HTTPException(502, 'Phản hồi /api/tags từ Ollama không hợp lệ')
        models = [m for m in raw_models if not any(h in m.lower() for h in EMBEDDING_HINTS)]
        if not models:
            raise HTTPException(503, 'Ollama đang chạy nhưng chưa có model hội thoại; hãy tải model trước')
        raw_model = data.get('model')
        target_model = ai_config._validate_model(raw_model) if raw_model is not None else ''
        if not target_model:
            target_model = auto_model or _pick_ollama_model(models, config_path=config_path)
        if target_model not in models:
            raise HTTPException(502, f'Ollama chưa có model "{target_model}"')
        try:
            chat_resp = requests.post(
                f'{url}/api/chat',
                json={
                    'model': target_model,
                    'stream': False,
                    'think': False,
                    'messages': [{'role': 'user', 'content': 'Trả lời đúng 1 từ: OK'}],
                    'options': {'temperature': 0.0},
                },
                timeout=20,
            )
            if chat_resp.status_code == 400:
                chat_resp = requests.post(
                    f'{url}/api/chat',
                    json={
                        'model': target_model,
                        'stream': False,
                        'messages': [{'role': 'user', 'content': 'Trả lời đúng 1 từ: OK'}],
                        'options': {'temperature': 0.0},
                    },
                    timeout=20,
                )
        except requests.Timeout:
            raise HTTPException(504, f'Ollama phản hồi quá thời gian với model "{target_model}"')
        except requests.RequestException:
            raise HTTPException(503, f'Không kết nối được Ollama tại {url}')
        if chat_resp.status_code != 200:
            raise HTTPException(502, f'Ollama trả về lỗi HTTP {chat_resp.status_code}')
        return {
            'ok': True,
            'provider': 'ollama',
            'model': target_model,
            'detail': f'Kết nối Ollama thành công ({target_model})',
        }

    rt_prov = runtime['providers'][prov]
    meta = ai_config.PROVIDER_DEFAULTS[prov]
    raw_model = data.get('model')
    target_model = (ai_config._validate_model(raw_model) if raw_model is not None else '') or auto_model or rt_prov['model']
    raw_key = data.get('api_key')
    key = (ai_config._validate_api_key(raw_key) if raw_key is not None else '') or rt_prov['api_key']
    if not key:
        raise HTTPException(422, f'Chưa có API key cho {meta["label"]}')

    sys_ping = 'Bạn là trợ lý kiểm tra kết nối.'
    usr_ping = 'Trả lời đúng 1 từ: OK'
    if prov == 'anthropic':
        reply = _call_anthropic_text(sys_ping, usr_ping, target_model, timeout=20, api_key=key, config_path=config_path)
    elif prov == 'gemini':
        reply = _call_gemini_text(sys_ping, usr_ping, target_model, timeout=20, api_key=key, config_path=config_path)
    else:
        if 'base_url' in data and data['base_url'] is not None:
            raw_base = data['base_url']
            if not isinstance(raw_base, str):
                raise HTTPException(422, 'base_url không hợp lệ')
            base_input = raw_base.strip() or meta['default_base_url']
        else:
            base_input = rt_prov['base_url']
        clean_base = ai_config.validate_openai_base_url(base_input) or meta['default_base_url']
        reply = _call_openai_text(sys_ping, usr_ping, target_model, timeout=20, api_key=key, base_url=clean_base, config_path=config_path)

    if not reply:
        raise HTTPException(502, f'{meta["label"]} trả về phản hồi rỗng')
    return {
        'ok': True,
        'provider': prov,
        'model': target_model,
        'detail': f'Kết nối {meta["label"]} thành công ({target_model})',
    }


def generate_ship_spec(
    prompt: str,
    ships_dir: Path,
    provider: str | None = None,
    config_path: Path | None = None,
) -> dict:
    clean_prompt = (prompt or '').strip()
    if not clean_prompt:
        raise HTTPException(422, 'Hãy nhập tên hoặc mô tả tàu cần tạo')
    if len(clean_prompt) > 1000:
        raise HTTPException(422, 'Mô tả tàu tối đa 1000 ký tự')

    if config_path is None:
        res = call_text_llm(
            SYSTEM_PROMPT,
            f'Tạo thông số JSON cho tàu: {clean_prompt}',
            provider=provider,
            json_schema=SHIP_SPEC_SCHEMA,
        )
    else:
        res = _call_text_llm_with_config(
            SYSTEM_PROMPT,
            f'Tạo thông số JSON cho tàu: {clean_prompt}',
            provider=provider,
            json_schema=SHIP_SPEC_SCHEMA,
            config_path=config_path,
        )
    raw = _extract_json_object(res['text'])
    clamped = _clamp_llm_spec(raw)
    # Run through strict normalizer to guarantee valid dimensions and non-overlapping holds
    normalized = ship_importer.normalize_ship_spec(clamped, '', '', ships_dir)
    # Keep concise user-friendly spec for preview/editing while guaranteeing valid build
    preview_spec = {
        'name': normalized['name'],
        'vessel_type': normalized['vessel_type'],
        'dwt': normalized['dwt'],
        'loa_m': normalized['loa_m'],
        'beam_m': normalized['beam_m'],
        'depth_m': normalized['depth_m'],
        'draft_m': normalized['draft_m'],
        'hold_count': len(normalized['holds']),
        'crane_count': len(normalized['cranes']),
        'colors': normalized['colors'],
    }
    return {
        'provider': res['provider'],
        'label': res['label'],
        'model': res['model'],
        'spec': preview_spec,
        'normalized': normalized,
    }
