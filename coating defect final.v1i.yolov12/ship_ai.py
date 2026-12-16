"""LLM integration for generating parametric 3D ship specifications.

Supports local Ollama (default when running, zero API key required) plus optional
Cloud APIs configured via environment variables or a private `.env` file:
  - SHIP_AI_PROVIDER: auto | ollama | anthropic | gemini
  - OLLAMA_HOST: loopback URL only (default http://127.0.0.1:11434)
  - OLLAMA_MODEL: preferred Ollama chat model (default gemma4:12b)
  - ANTHROPIC_API_KEY / CLAUDE_SHIP_MODEL (default claude-opus-5-5)
  - GEMINI_API_KEY / GEMINI_SHIP_MODEL (default gemini-2.5-flash)
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

import requests
from fastapi import HTTPException

import ship_importer

APP_DIR = Path(__file__).resolve().parent
EMBEDDING_HINTS = ('embed', 'bge-', 'nomic-embed', 'mxbai-embed', 'minilm', 'rerank')
LOOPBACK_HOSTS = {'127.0.0.1', 'localhost', '::1'}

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
    try:
        from dotenv import load_dotenv
        env_path = APP_DIR / '.env'
        if env_path.is_file():
            load_dotenv(env_path, override=False)
    except ImportError:
        pass


def _ollama_url() -> str:
    raw = (os.getenv('OLLAMA_HOST') or 'http://127.0.0.1:11434').strip().rstrip('/')
    if '://' not in raw:
        raw = 'http://' + raw
    parsed = urlsplit(raw)
    if parsed.scheme not in {'http', 'https'} or (parsed.hostname or '').lower() not in LOOPBACK_HOSTS:
        raise HTTPException(400, 'OLLAMA_HOST chỉ được phép trỏ tới địa chỉ cục bộ (127.0.0.1 / localhost)')
    return f'{parsed.scheme}://{parsed.netloc}'


def _ollama_models() -> list[str]:
    try:
        url = _ollama_url()
        resp = requests.get(f'{url}/api/tags', timeout=2.0)
        if resp.status_code != 200:
            return []
        models = [m.get('name', '') for m in resp.json().get('models', []) if m.get('name')]
        return [m for m in models if not any(h in m.lower() for h in EMBEDDING_HINTS)]
    except Exception:
        return []


def _pick_ollama_model(models: list[str]) -> str:
    preferred = (os.getenv('OLLAMA_MODEL') or '').strip()
    if preferred and preferred in models:
        return preferred
    for hint in ('gemma4', 'qwen', 'llama3', 'gemma', 'mistral'):
        for m in models:
            if hint in m.lower():
                return m
    return models[0] if models else (preferred or 'gemma4:12b')


def _has_package(name: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(name) is not None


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


def ai_status() -> dict:
    _load_env()
    mode = (os.getenv('SHIP_AI_PROVIDER') or 'auto').strip().lower()
    available: list[dict] = []

    if os.getenv('ANTHROPIC_API_KEY') and _has_package('anthropic'):
        available.append({
            'provider': 'anthropic',
            'model': os.getenv('CLAUDE_SHIP_MODEL') or 'claude-opus-5-5',
            'label': 'Claude API',
        })
    if os.getenv('GEMINI_API_KEY') and _has_package('google.genai'):
        available.append({
            'provider': 'gemini',
            'model': os.getenv('GEMINI_SHIP_MODEL') or 'gemini-2.5-flash',
            'label': 'Gemini API',
        })
    ollama_models = _ollama_models()
    if ollama_models:
        available.append({
            'provider': 'ollama',
            'model': _pick_ollama_model(ollama_models),
            'label': 'Ollama cục bộ',
        })

    selected = None
    if mode in {'anthropic', 'gemini', 'ollama'}:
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
    return {
        'ready': False,
        'provider': mode,
        'model': '',
        'label': '',
        'available': [],
        'detail': 'Chưa kết nối AI (bật Ollama cục bộ hoặc cấu hình ANTHROPIC_API_KEY / GEMINI_API_KEY trong .env)',
    }


def _call_ollama(prompt: str, model: str) -> dict:
    url = _ollama_url()
    payload = {
        'model': model,
        'stream': False,
        'think': False,
        'format': SHIP_SPEC_SCHEMA,
        'messages': [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': f'Tạo thông số JSON cho tàu: {prompt}'},
        ],
        'options': {'temperature': 0.2},
    }
    try:
        resp = requests.post(f'{url}/api/chat', json=payload, timeout=120)
        if resp.status_code == 400:
            payload.pop('think', None)
            resp = requests.post(f'{url}/api/chat', json=payload, timeout=120)
    except requests.Timeout:
        raise HTTPException(504, 'Ollama xử lý quá thời gian (120 giây); hãy thử lại')
    except requests.RequestException:
        raise HTTPException(503, 'Không kết nối được Ollama tại 127.0.0.1:11434')
    if resp.status_code != 200:
        raise HTTPException(502, f'Ollama trả về lỗi HTTP {resp.status_code}')
    try:
        content = resp.json().get('message', {}).get('content', '')
    except ValueError:
        raise HTTPException(502, 'Phản hồi từ Ollama không hợp lệ')
    return _extract_json_object(content)


def _call_anthropic(prompt: str, model: str) -> dict:
    try:
        import anthropic
    except ImportError:
        raise HTTPException(503, 'Chưa cài gói anthropic (chạy: pip install anthropic)')
    client = anthropic.Anthropic(timeout=60.0)
    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=4096,
            thinking={'type': 'adaptive'},
            betas=['server-side-fallback-2026-07-01'],
            fallbacks='default',
            system=SYSTEM_PROMPT,
            messages=[{'role': 'user', 'content': f'Tạo thông số JSON cho tàu: {prompt}'}],
            output_config={
                'effort': 'low',
                'format': {'type': 'json_schema', 'schema': SHIP_SPEC_SCHEMA},
            },
        )
    except anthropic.AuthenticationError:
        raise HTTPException(502, 'ANTHROPIC_API_KEY không hợp lệ')
    except anthropic.RateLimitError:
        raise HTTPException(429, 'Claude API đang bị giới hạn tần suất; thử lại sau')
    except anthropic.APITimeoutError:
        raise HTTPException(504, 'Claude API phản hồi quá thời gian')
    except anthropic.APIError:
        raise HTTPException(502, 'Lỗi kết nối Claude API')

    if response.stop_reason == 'refusal':
        raise HTTPException(422, 'Claude từ chối yêu cầu này; hãy mô tả rõ thông số tàu cần dựng')
    text = next((b.text for b in response.content if b.type == 'text'), '')
    return _extract_json_object(text)


def _call_gemini(prompt: str, model: str) -> dict:
    try:
        from google import genai
        from google.genai import types
    except ImportError:
        raise HTTPException(503, 'Chưa cài gói google-genai (chạy: pip install google-genai)')
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise HTTPException(503, 'Chưa cấu hình GEMINI_API_KEY')
    client = genai.Client(api_key=api_key)
    try:
        response = client.models.generate_content(
            model=model,
            contents=f'{SYSTEM_PROMPT}\n\nYêu cầu tàu: {prompt}',
            config=types.GenerateContentConfig(
                response_mime_type='application/json',
                temperature=0.2,
            ),
        )
    except Exception:
        raise HTTPException(502, 'Lỗi gọi Gemini API; kiểm tra GEMINI_API_KEY và kết nối mạng')
    return _extract_json_object(getattr(response, 'text', '') or '')


def generate_ship_spec(prompt: str, ships_dir: Path, provider: str | None = None) -> dict:
    clean_prompt = (prompt or '').strip()
    if not clean_prompt:
        raise HTTPException(422, 'Hãy nhập tên hoặc mô tả tàu cần tạo')
    if len(clean_prompt) > 1000:
        raise HTTPException(422, 'Mô tả tàu tối đa 1000 ký tự')

    status = ai_status()
    chosen = None
    if provider and provider.strip().lower() in {'ollama', 'anthropic', 'gemini'}:
        wanted = provider.strip().lower()
        chosen = next((a for a in status['available'] if a['provider'] == wanted), None)
        if not chosen:
            raise HTTPException(503, f'Nguồn AI "{wanted}" chưa sẵn sàng trên máy chủ')
    elif status['ready']:
        chosen = {'provider': status['provider'], 'model': status['model'], 'label': status['label']}
    else:
        raise HTTPException(503, status['detail'])

    prov = chosen['provider']
    model = chosen['model']
    if prov == 'ollama':
        raw = _call_ollama(clean_prompt, model)
    elif prov == 'anthropic':
        raw = _call_anthropic(clean_prompt, model)
    elif prov == 'gemini':
        raw = _call_gemini(clean_prompt, model)
    else:
        raise HTTPException(503, 'Nguồn AI không được hỗ trợ')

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
        'provider': prov,
        'label': chosen['label'],
        'model': model,
        'spec': preview_spec,
        'normalized': normalized,
    }
