"""Tests for AI-assisted cleanliness statistics and single-inspection report generation."""
import json
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException

from test_inspection_api import api, image, login
import report_ai
import ship_ai

CALIBRATION = {
    'image_points': [[0, 0], [100, 0], [100, 80], [0, 80]],
    'map_points': [[0, 0], [1, 0], [1, 1], [0, 1]],
}


def _ok(response):
    assert response.status_code == 200, response.text
    return response.json()


def _setup_vessel_and_hold(client):
    vessel = _ok(client.post('/api/vessels', json={'name': 'MV Pacific Star', 'type': 'Supramax'}))
    hold = _ok(client.post(
        f"/api/vessels/{vessel['id']}/holds",
        json={'name': 'Hầm 1', 'position': 'Trước', 'length': 24, 'width': 18, 'height': 14},
    ))
    return vessel, hold


def _scan(client, hold_id, face='floor', calibration=CALIBRATION):
    data = {'hold_id': hold_id, 'face': face, 'conf': '0.25'}
    if calibration is not None:
        data['calibration'] = json.dumps(calibration)
    return _ok(client.post('/api/inspections', data=data, files={'file': ('sample.png', image(), 'image/png')}))


def _extract_prompt_payload(user_prompt: str) -> dict:
    marker = 'dựa trên dữ liệu JSON sau:\n'
    idx = user_prompt.index(marker)
    return json.loads(user_prompt[idx + len(marker):])


def test_ai_report_zero_records_skips_llm(api, monkeypatch):
    client, _, _ = api
    login(api)
    _, hold = _setup_vessel_and_hold(client)

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return {'provider': 'ollama', 'label': 'Ollama', 'model': 'gemma4:12b', 'text': 'unexpected'}

    monkeypatch.setattr(ship_ai, 'call_text_llm', fail_if_called)

    resp = client.post('/api/statistics/ai-report', json={'hold_id': hold['id'], 'style': 'detailed'})
    assert resp.status_code == 422
    assert called is False


def test_ai_report_filters_stats_snapshot_and_disclaimer(api, monkeypatch):
    client, _, _ = api
    login(api)
    vessel, hold = _setup_vessel_and_hold(client)

    rec_floor = _scan(client, hold['id'], face='floor')
    _scan(client, hold['id'], face='fore')

    captured = {}

    def fake_llm(system_prompt, user_prompt, **kwargs):
        captured['system'] = system_prompt
        captured['payload'] = _extract_prompt_payload(user_prompt)
        return {
            'provider': 'ollama',
            'label': 'Ollama cục bộ',
            'model': 'gemma4:12b',
            'text': 'Báo cáo kiểm tra hầm 1: phát hiện trên đáy hầm.',
        }

    monkeypatch.setattr(ship_ai, 'call_text_llm', fake_llm)

    resp = _ok(client.post('/api/statistics/ai-report', json={
        'hold_id': hold['id'],
        'face': 'floor',
        'style': 'summary',
    }))
    assert resp['ok'] is True
    assert resp['provider'] == 'ollama'
    assert resp['model'] == 'gemma4:12b'
    assert resp['report_text'].endswith(report_ai.DISCLAIMER)
    assert resp['stats_snapshot']['inspection_count'] == 1
    assert resp['stats_snapshot']['inspections_by_face']['floor'] == 1
    assert resp['stats_snapshot']['inspections_by_face']['fore'] == 0

    payload = captured['payload']
    assert payload['style'] == 'summary'
    assert payload['scope']['vessel_and_hold']['vessel_name'] == vessel['name']
    assert payload['scope']['vessel_and_hold']['hold_name'] == hold['name']
    assert payload['scope']['face'] == 'floor'
    assert payload['statistics']['inspection_count'] == 1

    # Date filter excluding all records returns 422 without calling LLM
    future_start = (datetime.now(timezone.utc) + timedelta(days=2)).isoformat()
    monkeypatch.setattr(ship_ai, 'call_text_llm', lambda *a, **kw: (_ for _ in ()).throw(AssertionError('LLM should not run')))
    empty_resp = client.post('/api/statistics/ai-report', json={
        'hold_id': hold['id'],
        'start': future_start,
        'style': 'detailed',
    })
    assert empty_resp.status_code == 422

    # Single-inspection mode attaches selected_inspection
    monkeypatch.setattr(ship_ai, 'call_text_llm', fake_llm)
    single_resp = _ok(client.post('/api/statistics/ai-report', json={
        'hold_id': hold['id'],
        'inspection_id': rec_floor['id'],
        'style': 'detailed',
    }))
    assert single_resp['ok'] is True
    assert captured['payload']['selected_inspection']['id'] == rec_floor['id']


def test_ai_report_owner_isolation_and_inspector_access(api, monkeypatch):
    client, store, _ = api
    login(api)
    _, admin_hold = _setup_vessel_and_hold(client)
    admin_rec = _scan(client, admin_hold['id'], face='floor')

    # Create inspector user and log in as inspector
    store.add_user('inspector1')
    pw = (store.directory / 'LOGIN_inspector1.txt').read_text(encoding='utf-8').splitlines()[1][10:]
    client.post('/api/logout')
    assert client.post('/api/login', json={'username': 'inspector1', 'password': pw}).status_code == 200

    # Inspector cannot read admin's hold or inspection
    assert client.post('/api/statistics/ai-report', json={'hold_id': admin_hold['id']}).status_code == 404
    assert client.post('/api/statistics/ai-report', json={'inspection_id': admin_rec['id']}).status_code == 404

    # Inspector CAN generate report for their own hold/data
    _, insp_hold = _setup_vessel_and_hold(client)
    _scan(client, insp_hold['id'], face='aft')

    monkeypatch.setattr(ship_ai, 'call_text_llm', lambda *a, **kw: {
        'provider': 'gemini',
        'label': 'Gemini API',
        'model': 'gemini-2.5-flash',
        'text': f'Báo cáo riêng của inspector1.\n\n{report_ai.DISCLAIMER}',
    })
    own_resp = _ok(client.post('/api/statistics/ai-report', json={'hold_id': insp_hold['id'], 'style': 'detailed'}))
    assert own_resp['ok'] is True
    assert own_resp['provider'] == 'gemini'
    assert own_resp['stats_snapshot']['inspection_count'] == 1
    assert own_resp['report_text'].count(report_ai.DISCLAIMER) == 1


def test_ai_report_llm_error_and_validation(api, monkeypatch):
    client, _, _ = api
    # Unauthenticated request is rejected with 401
    assert client.post('/api/statistics/ai-report', json={'style': 'detailed'}).status_code == 401

    login(api)
    _, hold = _setup_vessel_and_hold(client)
    _scan(client, hold['id'], face='floor')
    _scan(client, hold['id'], face='floor')

    assert client.post('/api/statistics/ai-report', json={'hold_id': hold['id'], 'style': 'unknown'}).status_code == 422
    assert client.post('/api/statistics/ai-report', json={'hold_id': hold['id'], 'extra': 1}).status_code == 422

    # Two identical calibrated scans produce recurring_locations in stats_snapshot
    captured = {}

    def fake_llm(system_prompt, user_prompt, **kwargs):
        captured['payload'] = _extract_prompt_payload(user_prompt)
        return {'provider': 'ollama', 'label': 'Ollama', 'model': 'gemma4:12b', 'text': 'Báo cáo lặp lại.'}

    monkeypatch.setattr(ship_ai, 'call_text_llm', fake_llm)
    rec_resp = _ok(client.post('/api/statistics/ai-report', json={'hold_id': hold['id'], 'style': 'detailed'}))
    assert rec_resp['stats_snapshot']['inspection_count'] == 2
    assert len(rec_resp['stats_snapshot']['recurring_locations']) >= 1
    assert captured['payload']['statistics']['recurring_locations'] == rec_resp['stats_snapshot']['recurring_locations']

    def raise_timeout(*args, **kwargs):
        raise HTTPException(504, 'Ollama xử lý quá thời gian (120 giây); hãy thử lại')

    monkeypatch.setattr(ship_ai, 'call_text_llm', raise_timeout)
    err_resp = client.post('/api/statistics/ai-report', json={'hold_id': hold['id'], 'style': 'detailed'})
    assert err_resp.status_code == 504
    assert 'quá thời gian' in err_resp.json()['detail']


def test_ai_report_inspection_id_syncs_hold_id_and_rejects_mismatch(api, monkeypatch):
    client, _, _ = api
    login(api)
    vessel, hold1 = _setup_vessel_and_hold(client)
    hold2 = _ok(client.post(
        f"/api/vessels/{vessel['id']}/holds",
        json={'name': 'Hầm 2', 'position': 'Giữa', 'length': 24, 'width': 18, 'height': 14},
    ))
    rec1 = _scan(client, hold1['id'], face='floor')
    _scan(client, hold2['id'], face='aft')

    captured = {}

    def fake_llm(system_prompt, user_prompt, **kwargs):
        captured['system'] = system_prompt
        captured['payload'] = _extract_prompt_payload(user_prompt)
        return {'provider': 'ollama', 'label': 'Ollama', 'model': 'gemma4:12b', 'text': 'Báo cáo hầm 1.'}

    monkeypatch.setattr(ship_ai, 'call_text_llm', fake_llm)

    # Passing only inspection_id must scope stats_snapshot to hold1 (1 inspection, not 2 across holds)
    resp = _ok(client.post('/api/statistics/ai-report', json={'inspection_id': rec1['id'], 'style': 'detailed'}))
    assert resp['stats_snapshot']['inspection_count'] == 1
    assert resp['stats_snapshot']['inspections_by_face']['floor'] == 1
    assert resp['stats_snapshot']['inspections_by_face']['aft'] == 0
    assert captured['payload']['scope']['hold_id'] == hold1['id']
    assert 'chưa có ảnh kiểm tra' in captured['system']

    # Passing mismatched hold_id and inspection_id must fail with 422
    mismatch = client.post('/api/statistics/ai-report', json={
        'hold_id': hold2['id'],
        'inspection_id': rec1['id'],
        'style': 'detailed',
    })
    assert mismatch.status_code == 422
