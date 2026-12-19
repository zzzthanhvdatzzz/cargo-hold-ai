"""AI-assisted cleanliness inspection report generator.

Builds grounded Vietnamese statistical and single-inspection reports from
server-side Domain statistics and cleanliness rules via ship_ai.call_text_llm.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi import HTTPException

import cleanliness
import ship_ai

DISCLAIMER = (
    'Báo cáo được AI tổng hợp từ kết quả nhận diện ảnh nhằm hỗ trợ công tác giám định; '
    'người kiểm tra phải xác minh trực tiếp tại hiện trường. '
    'Tài liệu này không phải chứng nhận vệ sinh hầm hàng.'
)

FACE_LABELS_VI = {
    'floor': 'Đáy hầm',
    'fore': 'Vách trước',
    'aft': 'Vách sau',
    'port': 'Vách trái',
    'starboard': 'Vách phải',
}

VERDICT_LABELS_VI = {
    'fail': 'Chưa đạt',
    'attention': 'Cần xác nhận',
    'pass': 'Chưa thấy yếu tố không đạt',
    'unassessed': 'Chưa đánh giá',
}

STATUS_LABELS_VI = {
    'open': 'Còn tồn tại / mở lại',
    'treated': 'Đã xử lý — chờ kiểm tra lại',
    'confirmed_clean': 'Đã xác nhận sạch',
}

SYSTEM_PROMPT = (
    'Bạn là trợ lý chuyên môn giám định vệ sinh hầm hàng tàu biển (chuẩn Grain clean). '
    'Nhiệm vụ: dựa TUYỆT ĐỐI vào dữ liệu JSON thống kê được cung cấp để viết báo cáo tổng hợp '
    'bằng tiếng Việt rõ ràng, mạch lạc, chuyên nghiệp.\n'
    'Quy tắc bắt buộc:\n'
    '1. Chỉ sử dụng đúng các con số, tên tàu, tên hầm, bề mặt, loại khuyết tật và trạng thái có trong dữ liệu đầu vào. '
    'TUYỆT ĐỐI KHÔNG tự bịa thêm số liệu, phần trăm hoặc chi tiết không có trong JSON.\n'
    '2. Cấu trúc báo cáo gồm 6 phần rõ ràng:\n'
    '   - Tiêu đề & Phạm vi kiểm tra (tàu, hầm, kích thước nếu có, mặt hầm, giai đoạn lọc, ngày lập báo cáo).\n'
    '   - Tóm tắt kết quả chung (số lượt quét, số lượt phát hiện, phân loại kết luận ảnh chưa đạt / cần xác nhận / chưa thấy lỗi / chưa đánh giá, số vị trí còn tồn tại so với đã xử lý và đã xác nhận sạch).\n'
    '   - Phân tích theo nhóm vấn đề vệ sinh (nhấn mạnh các nhóm chặn mức Grain clean gồm: chất bẩn/dầu, ẩm ướt/đọng nước, gỉ vảy/sơn bong rời) và phân bố theo từng mặt hầm (đáy, vách trước, sau, trái, phải).\n'
    '     LƯU Ý BẮT BUỘC VỀ TỪNG MẶT HẦM: nếu inspections_by_face[mặt] == 0 thì BẮT BUỘC ghi là "chưa có ảnh kiểm tra" (tuyệt đối không viết là "không phát hiện lỗi" hay "sạch"); chỉ ghi "đã quét, chưa thấy lỗi" khi inspections_by_face[mặt] > 0 và by_face[mặt] == 0.\n'
    '   - Danh sách các khu vực/vị trí xuất hiện lặp lại cần theo dõi sau vệ sinh (nếu có).\n'
    '   - Đề xuất hành động xử lý thực tế (quét rửa, làm khô, cạo gỉ vảy, kiểm tra lại tại hiện trường) bám sát quy tắc trong dữ liệu.\n'
    '   - Kết thúc bằng đúng câu miễn trừ trách nhiệm bắt buộc:\n'
    f'     "{DISCLAIMER}"\n'
    '3. Nếu style="summary", trình bày ngắn gọn dạng gạch đầu dòng súc tích nhưng vẫn đủ 6 phần và giữ nguyên câu miễn trừ.\n'
    '4. Nếu style="detailed", trình bày đầy đủ, phân tích chi tiết từng nhóm, từng mặt hầm và các vị trí lặp lại.'
)


def _hold_context(domain, owner: str, hold_id: str | None) -> dict | None:
    if not hold_id:
        return None
    with domain.store.connect() as db:
        hold = domain.get(db, owner, 'hold', hold_id)
        vessel = None
        if hold.get('vessel_id'):
            try:
                vessel = domain.get(db, owner, 'vessel', hold['vessel_id'])
            except HTTPException:
                vessel = None
    return {
        'vessel_id': vessel['id'] if vessel else hold.get('vessel_id'),
        'vessel_name': vessel.get('name', '') if vessel else '',
        'vessel_type': vessel.get('type', '') if vessel else '',
        'hold_id': hold['id'],
        'hold_name': hold.get('name', ''),
        'position': hold.get('position', ''),
        'length_m': hold.get('length'),
        'width_m': hold.get('width'),
        'height_m': hold.get('height'),
        'area_m2': hold.get('area'),
        'volume_m3': hold.get('volume'),
    }


def _inspection_context(domain, owner: str, inspection_id: str) -> tuple[dict, str | None]:
    with domain.store.connect() as db:
        rec = domain.record(db, owner, inspection_id)
    detections = []
    for d in rec.get('detections') or []:
        info = cleanliness.class_info(d.get('cls', ''))
        detections.append({
            'cls': d.get('cls', ''),
            'label_vi': d.get('label_vi') or info['label_vi'],
            'group': d.get('group') or info['group'],
            'group_label': d.get('group_label') or info['group_label'],
            'conf': d.get('conf'),
            'areaPct': d.get('areaPct'),
            'area_m2': d.get('area_m2'),
            'severity': d.get('severity'),
            'counted': d.get('counted', True),
            'location_id': d.get('location_id'),
            'location': d.get('location'),
        })
    detail = {
        'id': rec['id'],
        'filename': rec.get('filename', ''),
        'created_at': rec.get('created_at', ''),
        'hold_id': rec.get('hold_id'),
        'face': rec.get('face', ''),
        'face_label': FACE_LABELS_VI.get(rec.get('face', ''), rec.get('face', '')),
        'count': rec.get('count', len(detections)),
        'assessment': rec.get('assessment') or {},
        'area_m2': (rec.get('assessment') or {}).get('area_m2'),
        'detections': detections,
    }
    return detail, rec.get('hold_id')


def _ensure_disclaimer(text: str) -> str:
    cleaned = (text or '').strip()
    if DISCLAIMER in cleaned:
        return cleaned
    return f'{cleaned}\n\n{DISCLAIMER}' if cleaned else DISCLAIMER


def generate_statistics_report(
    domain,
    owner: str,
    *,
    hold_id: str | None = None,
    face: str | None = None,
    start: str | None = None,
    end: str | None = None,
    style: str = 'detailed',
    inspection_id: str | None = None,
) -> dict:
    clean_style = (style or 'detailed').strip().lower()
    if clean_style not in {'summary', 'detailed'}:
        raise HTTPException(422, 'Kiểu báo cáo chỉ hỗ trợ "summary" hoặc "detailed"')

    clean_hold_id = (hold_id or '').strip() or None
    clean_face = (face or '').strip() or None
    clean_start = (start or '').strip() or None
    clean_end = (end or '').strip() or None
    clean_inspection_id = (inspection_id or '').strip() or None

    inspection_detail = None
    record_hold_id = None
    if clean_inspection_id:
        inspection_detail, record_hold_id = _inspection_context(domain, owner, clean_inspection_id)

    if clean_hold_id and record_hold_id and clean_hold_id != record_hold_id:
        raise HTTPException(422, 'Hồ sơ ảnh không thuộc hầm đang chọn.')

    effective_hold_id = clean_hold_id or record_hold_id
    stats = domain.statistics(
        owner,
        hold_id=effective_hold_id,
        face=clean_face,
        start=clean_start,
        end=clean_end,
    )

    if not clean_inspection_id and stats['inspection_count'] == 0:
        raise HTTPException(
            422,
            'Chưa có dữ liệu kiểm tra trong bộ lọc hiện tại để tạo báo cáo AI.',
        )

    hold_ctx = None
    if effective_hold_id:
        try:
            hold_ctx = _hold_context(domain, owner, effective_hold_id)
        except HTTPException:
            hold_ctx = None

    generated_at = datetime.now(timezone.utc).isoformat()
    cleanliness_rules = {
        key: {
            'label_vi': val['label_vi'],
            'blocking': val['blocking'],
            'action': val['action'],
        }
        for key, val in cleanliness.GROUPS.items()
    }

    payload = {
        'style': clean_style,
        'generated_at': generated_at,
        'scope': {
            'hold_id': effective_hold_id,
            'vessel_and_hold': hold_ctx,
            'face': clean_face,
            'face_label': FACE_LABELS_VI.get(clean_face, 'Tất cả bề mặt') if clean_face else 'Tất cả bề mặt',
            'start': clean_start,
            'end': clean_end,
        },
        'statistics': stats,
        'labels': {
            'faces': FACE_LABELS_VI,
            'verdicts': VERDICT_LABELS_VI,
            'statuses': STATUS_LABELS_VI,
        },
        'cleanliness_rules': cleanliness_rules,
    }
    if inspection_detail is not None:
        payload['selected_inspection'] = inspection_detail

    user_prompt = (
        f'Hãy tạo báo cáo kiểm tra vệ sinh hầm hàng (style="{clean_style}") '
        'dựa trên dữ liệu JSON sau:\n'
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )
    res = ship_ai.call_text_llm(SYSTEM_PROMPT, user_prompt)
    report_text = _ensure_disclaimer(res['text'])
    return {
        'ok': True,
        'provider': res['provider'],
        'model': res['model'],
        'generated_at': generated_at,
        'report_text': report_text,
        'stats_snapshot': stats,
    }
