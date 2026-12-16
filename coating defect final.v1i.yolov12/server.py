#!/usr/bin/env python3
"""Authenticated cargo hold cleanliness inspection API. Run: python server.py --port 8001."""
import argparse
import json
import math
import secrets
import socket
import threading
import warnings
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from PIL import Image, ImageOps
from auth_store import AuthStore, SESSION_SECONDS
import cleanliness
from ship_importer import MAX_SHIP_UPLOAD

APP_DIR = Path(__file__).resolve().parent
DASHBOARD = APP_DIR / 'CargoHold_AI_Project/code/dashboard'
INDEX = DASHBOARD / 'index.html'
MAX_UPLOAD = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000
COOKIE = 'cargo_session'
FACES = {'floor', 'fore', 'aft', 'port', 'starboard'}
MODEL_REGISTRY = APP_DIR / 'models.json'
# Inference settings; changed from the command line in main().
# imgsz None keeps the size stored in the weights. tiling: 'auto' slices very large photos.
_config = {'imgsz': None, 'tiling': 'auto', 'tile_size': None, 'nms_iou': 0.5}
app = FastAPI(title='Hỗ trợ kiểm tra vệ sinh hầm hàng')
app.mount('/hold3d', StaticFiles(directory=APP_DIR / 'CargoHold_AI_Project/code/hold3d', html=True), name='hold3d')
app.mount('/dashboard-assets', StaticFiles(directory=DASHBOARD, check_dir=False), name='dashboard-assets')
_state = {'model': None, 'path': '', 'error': '', 'unknown_classes': []}
_store = None
_store_lock = threading.Lock()
_model_lock = threading.RLock()


def get_store():
    global _store
    with _store_lock:
        if _store is None:
            _store = AuthStore()
    return _store


def same_origin(request):
    origin = request.headers.get('origin')
    if request.headers.get('sec-fetch-site') == 'cross-site':
        return False
    # Non-browser API clients may omit Origin. Browser writes must match exactly.
    if origin is None:
        return True
    try:
        parsed = urlsplit(origin)
        return (parsed.scheme in {'http', 'https'} and not parsed.username
                and not parsed.password and not parsed.path and not parsed.query
                and not parsed.fragment and parsed.scheme == request.url.scheme
                and parsed.netloc.lower() == request.url.netloc.lower())
    except ValueError:
        return False


@app.middleware('http')
async def security(request: Request, call_next):
    path = request.url.path
    if path.startswith('/api/'):
        if request.method not in {'GET', 'HEAD', 'OPTIONS'} and not same_origin(request):
            return JSONResponse({'detail': 'Origin không được phép'}, status_code=403)
        if path not in {'/api/login', '/api/health'}:
            username = await run_in_threadpool(get_store().session, request.cookies.get(COOKIE))
            if not username:
                return JSONResponse({'detail': 'Vui lòng đăng nhập'}, status_code=401)
            request.state.username = username
            request.state.role = await run_in_threadpool(get_store().role, username)
        length = request.headers.get('content-length')
        if length:
            max_body = MAX_SHIP_UPLOAD if path == '/api/ship-models' and request.method == 'POST' else MAX_UPLOAD
            try:
                if int(length) < 0 or int(length) > max_body + 1024 * 1024:
                    limit_mb = max_body // (1024 * 1024)
                    return JSONResponse({'detail': f'Tệp vượt quá giới hạn {limit_mb} MB'}, status_code=413)
            except ValueError:
                return JSONResponse({'detail': 'Content-Length không hợp lệ'}, status_code=400)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    if path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


@app.post('/api/login')
async def login(request: Request):
    store = get_store()
    if not await run_in_threadpool(store.allow_login, request.client.host if request.client else 'unknown'):
        raise HTTPException(429, 'Thử lại sau 5 phút', headers={'Retry-After': '300'})
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > 8192:
            raise HTTPException(413, 'Yêu cầu quá lớn')
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(422, 'JSON không hợp lệ')
    if (not isinstance(data, dict) or set(data) != {'username', 'password'}
            or not isinstance(data['username'], str) or not isinstance(data['password'], str)
            or not 1 <= len(data['username']) <= 100 or not 1 <= len(data['password']) <= 1024):
        raise HTTPException(422, 'Thông tin đăng nhập không hợp lệ')
    token = await run_in_threadpool(store.login, data['username'], data['password'])
    if not token:
        raise HTTPException(401, 'Tên đăng nhập hoặc mật khẩu không đúng')
    # Rotate an existing browser session on successful login.
    store.logout(request.cookies.get(COOKIE))
    response = JSONResponse({'user': {'username': data['username']}})
    response.set_cookie(COOKIE, token, httponly=True, samesite='strict',
                        secure=request.url.scheme == 'https', max_age=SESSION_SECONDS, path='/')
    return response


@app.get('/api/session')
def session(request: Request):
    return {'user': {'username': request.state.username, 'role': request.state.role}}


@app.post('/api/logout')
def logout(request: Request):
    get_store().logout(request.cookies.get(COOKIE))
    response = JSONResponse({'ok': True})
    response.delete_cookie(COOKIE, path='/', httponly=True, samesite='strict')
    return response


@app.post('/api/password')
async def change_password(request: Request):
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw) > 8192:
            raise HTTPException(413, 'Yêu cầu quá lớn')
    try:
        data = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        raise HTTPException(422, 'JSON không hợp lệ')
    if (not isinstance(data, dict) or set(data) != {'current_password', 'new_password'}
            or not isinstance(data['current_password'], str) or not isinstance(data['new_password'], str)
            or not 1 <= len(data['current_password']) <= 1024):
        raise HTTPException(422, 'Thông tin đổi mật khẩu không hợp lệ')
    if not 8 <= len(data['new_password']) <= 1024:
        raise HTTPException(422, 'Mật khẩu mới phải dài từ 8 đến 1024 ký tự')
    if data['new_password'] == data['current_password']:
        raise HTTPException(422, 'Mật khẩu mới phải khác mật khẩu hiện tại')
    token = await run_in_threadpool(get_store().change_password, request.state.username,
                                    data['current_password'], data['new_password'])
    if not token:
        raise HTTPException(400, 'Mật khẩu hiện tại không đúng')
    response = JSONResponse({'ok': True})
    response.set_cookie(COOKIE, token, httponly=True, samesite='strict',
                        secure=request.url.scheme == 'https', max_age=SESSION_SECONDS, path='/')
    return response


def registry() -> dict:
    """Allowed weights. Only files listed in models.json can be loaded from the UI."""
    try:
        data = json.loads(MODEL_REGISTRY.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {'default': '', 'models': []}
    models = [m for m in data.get('models', []) if isinstance(m, dict) and isinstance(m.get('name'), str)]
    return {'default': data.get('default', ''), 'models': models}


def find_model() -> Path | None:
    """Default task model from models.json. Never falls back to generic (COCO) weights."""
    default = registry()['default']
    if default:
        path = (APP_DIR / default).resolve()
        if path.is_file():
            return path
    return None


def load_model(path: Path) -> None:
    with _model_lock:
        _state.update(model=None, path='', error='', unknown_classes=[])
        try:
            from ultralytics import YOLO
            model = YOLO(str(path))
            names = list((getattr(model, 'names', {}) or {}).values())
            check = cleanliness.check_model_classes(names)
            if not check['ok']:
                _state['error'] = check['message']
                return
            resolved = path.resolve()
            model_name = str(resolved.relative_to(APP_DIR)) if APP_DIR in resolved.parents else path.name
            _state.update(model=model, path=model_name, unknown_classes=check['unknown'])
        except ImportError:
            _state['error'] = 'chưa cài ultralytics'
        except Exception:
            _state['error'] = 'Không nạp được mô hình'


@app.get('/')
def index():
    if not INDEX.exists():
        raise HTTPException(500, 'Thiếu dashboard/index.html')
    return FileResponse(INDEX)


@app.get('/api/health')
def health():
    ready = _state['model'] is not None
    return {'ok': True, 'model_ready': ready,
            'model': _state['path'] if ready else _state['error'] or 'chưa nạp',
            'classes': len(getattr(_state['model'], 'names', {}) or {}),
            'unknown_classes': _state.get('unknown_classes', [])}


@app.get('/api/models')
def list_models():
    items = []
    for entry in registry()['models']:
        p = (APP_DIR / entry['name']).resolve()
        if APP_DIR in p.parents and p.is_file():
            items.append({'name': entry['name'], 'label': entry.get('label', entry['name']),
                          'size_mb': round(p.stat().st_size / 1_000_000, 1)})
    return {'models': items, 'current': _state['path']}


@app.post('/api/model')
def switch_model(request: Request, name: str = Form(...)):
    if len(name) > 512 or '\x00' in name:
        raise HTTPException(400, 'Tên không hợp lệ')
    target = (APP_DIR / name).resolve()
    if APP_DIR not in target.parents or target.suffix.lower() != '.pt':
        raise HTTPException(400, 'Đường dẫn không hợp lệ')
    if name not in {m['name'] for m in registry()['models']}:
        raise HTTPException(400, 'Mô hình không có trong danh sách models.json')
    if getattr(request.state, 'role', '') != 'admin':
        raise HTTPException(403, 'Chỉ quản trị viên được đổi mô hình dùng chung')
    if not target.is_file():
        raise HTTPException(404, 'Không thấy tệp mô hình')
    with _model_lock:
        load_model(target)
        if _state['model'] is None:
            raise HTTPException(503, _state['error'])
        names = list(getattr(_state['model'], 'names', {}).values())
        return {'ok': True, 'model': target.name, 'classes': len(names), 'class_names': names[:20]}


def _predict_once(model, image, conf, offset=(0.0, 0.0)):
    """One forward pass. Returns raw detections with boxes and mask polygons in image pixels."""
    kwargs = {'source': image, 'conf': conf, 'verbose': False}
    if _config['imgsz']:
        kwargs['imgsz'] = _config['imgsz']
    res = model.predict(**kwargs)[0]
    names = getattr(res, 'names', {}) or {}
    polygons = None
    masks = getattr(res, 'masks', None)
    if masks is not None:
        try:
            polygons = list(masks.xy)
        except Exception:
            polygons = None
    ox, oy = offset
    found = []
    for index, box in enumerate(res.boxes):
        cls_id = int(box.cls[0].item())
        coords = [float(v) for v in box.xyxy[0].tolist()]
        score = float(box.conf[0].item())
        if not all(math.isfinite(v) for v in coords + [score]):
            raise ValueError('Invalid model output')
        polygon = None
        if polygons is not None and index < len(polygons) and len(polygons[index]) >= 3:
            polygon = [[float(x) + ox, float(y) + oy] for x, y in polygons[index]]
            if not all(math.isfinite(v) for p in polygon for v in p):
                polygon = None
        found.append({'cls': names.get(cls_id, str(cls_id)), 'conf': score,
                      'box': [coords[0] + ox, coords[1] + oy, coords[2] + ox, coords[3] + oy],
                      'polygon': polygon})
    return found


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0


def _merge(found, iou):
    """Class-wise NMS for detections coming from overlapping tiles and the full image."""
    kept = []
    for item in sorted(found, key=lambda d: -d['conf']):
        if all(k['cls'] != item['cls'] or _iou(k['box'], item['box']) < iou for k in kept):
            kept.append(item)
    return kept


def _tiles(width, height):
    base = _config['imgsz'] or 640
    mode = _config['tiling']
    if mode == 'off' or (mode == 'auto' and max(width, height) <= 3 * base):
        return []
    size = _config['tile_size'] or 2 * base
    if max(width, height) <= size:
        return []
    stride = int(size * 0.8)
    xs = list(range(0, max(1, width - size), stride)) + [max(0, width - size)]
    ys = list(range(0, max(1, height - size), stride)) + [max(0, height - size)]
    return sorted({(x, y, min(width, x + size), min(height, y + size)) for x in xs for y in ys})


def run_model(model, img, conf):
    """Full-image pass plus optional sliced passes so small defects survive downscaling."""
    found = _predict_once(model, img, conf)
    tiles = _tiles(*img.size)
    for x1, y1, x2, y2 in tiles:
        found.extend(_predict_once(model, img.crop((x1, y1, x2, y2)), conf, (x1, y1)))
    return (_merge(found, _config['nms_iou']) if tiles else found), len(tiles)


def infer(raw, conf):
    if not math.isfinite(conf) or not 0 <= conf <= 1:
        raise HTTPException(422, 'conf phải trong khoảng 0–1')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                width, height = source.size
                if width < 1 or height < 1 or width > 16384 or height > 16384 or width * height > MAX_PIXELS:
                    raise HTTPException(400, 'Kích thước ảnh vượt giới hạn')
                img = ImageOps.exif_transpose(source).convert('RGB')
                width, height = img.size
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, 'Tệp gửi lên không phải ảnh hợp lệ')
    with _model_lock:
        if _state['model'] is None:
            raise HTTPException(503, 'Mô hình chưa sẵn sàng')
        try:
            model_name = _state['path']
            found, tile_count = run_model(_state['model'], img, conf)
        except Exception:
            raise HTTPException(500, 'Lỗi suy luận mô hình')
    detections = []
    for item in found:
        x1, y1, x2, y2 = item['box']
        box = [max(0.0, min(width, x1)), max(0.0, min(height, y1)), max(0.0, min(width, x2)), max(0.0, min(height, y2))]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        detection = {'id': len(detections), 'cls': item['cls'], 'conf': round(item['conf'], 4), 'box': box}
        if item['polygon']:
            polygon = cleanliness.simplify_polygon(item['polygon'])
            if len(polygon) >= 3 and cleanliness.polygon_area(polygon) > 0:
                detection['polygon'] = polygon
        detections.append(cleanliness.annotate(detection, width, height))
    normalized = BytesIO()
    img.save(normalized, format='JPEG', quality=90)
    return {'width': width, 'height': height, 'model': model_name, 'count': len(detections), 'detections': detections,
            'inference': {'imgsz': _config['imgsz'], 'tiles': tile_count},
            'assessment': cleanliness.assess(detections, width, height)}, normalized.getvalue()


async def run_prediction(file, conf):
    try:
        raw = await file.read(MAX_UPLOAD + 1)
    finally:
        await file.close()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, 'Tệp vượt quá giới hạn 20 MB')
    return await run_in_threadpool(infer, raw, conf)


@app.post('/api/predict')
async def predict(file: UploadFile = File(...), conf: float = Form(0.25)):
    result, _ = await run_prediction(file, conf)
    return result


def _detect_aruco_quad(raw: bytes):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                width, height = source.size
                if width < 1 or height < 1 or width > 16384 or height > 16384 or width * height > MAX_PIXELS:
                    raise HTTPException(400, 'Kích thước ảnh vượt giới hạn')
                img = ImageOps.exif_transpose(source).convert('RGB')
                width, height = img.size
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(400, 'Tệp gửi lên không phải ảnh hợp lệ')
    try:
        import cv2
        import numpy as np
    except ImportError:
        raise HTTPException(503, 'Máy chủ chưa cài OpenCV để nhận diện thẻ ArUco')
    if not hasattr(cv2, 'aruco'):
        raise HTTPException(503, 'OpenCV không hỗ trợ module aruco')
    gray = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {'found': False, 'width': width, 'height': height, 'detected_ids': [],
                'detail': 'Không tìm thấy đủ 4 thẻ ArUco (ID 0, 1, 2, 3) trong ảnh.'}
    centers = {}
    for c, mid in zip(corners, ids.flatten()):
        pts = c[0]
        centers[int(mid)] = [float(pts[:, 0].mean()), float(pts[:, 1].mean())]
    if all(i in centers for i in (0, 1, 2, 3)):
        # Order: ID 0 top-left (0,1), ID 1 top-right (1,1), ID 2 bottom-right (1,0), ID 3 bottom-left (0,0)
        return {
            'found': True,
            'width': width,
            'height': height,
            'detected_ids': sorted(centers.keys()),
            'image_points': [centers[0], centers[1], centers[2], centers[3]],
            'map_points': [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
        }
    return {
        'found': False,
        'width': width,
        'height': height,
        'detected_ids': sorted(centers.keys()),
        'detail': f'Mới thấy thẻ ID {sorted(centers.keys())}; cần đủ 4 thẻ ArUco ID 0, 1, 2, 3 ở 4 góc.',
    }


@app.post('/api/detect-markers')
async def detect_markers(file: UploadFile = File(...)):
    try:
        raw = await file.read(MAX_UPLOAD + 1)
    finally:
        await file.close()
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, 'Tệp vượt quá giới hạn 20 MB')
    return await run_in_threadpool(_detect_aruco_quad, raw)


@app.post('/api/inspections')
async def create_inspection(request: Request, file: UploadFile = File(...), conf: float = Form(0.25), face: str = Form(...),
                            hold_id: str | None = Form(None), calibration: str | None = Form(None), baseline_id: str | None = Form(None)):
    from inspection_domain import Domain
    if face not in FACES:
        raise HTTPException(422, 'Mặt hầm không hợp lệ')
    domain = Domain(get_store())
    hold_snapshot = await run_in_threadpool(domain.validate_context, request.state.username, hold_id, face, baseline_id)
    calibration_data = None
    if calibration:
        if not hold_id or len(calibration) > 8192:
            raise HTTPException(422, 'Hiệu chuẩn cần hầm hợp lệ và tối đa 8192 ký tự')
        try:
            calibration_data = json.loads(calibration)
        except (ValueError, TypeError):
            raise HTTPException(422, 'JSON hiệu chuẩn không hợp lệ')
        if not isinstance(calibration_data, dict):
            raise HTTPException(422, 'Hiệu chuẩn phải là đối tượng JSON')
    filename = (file.filename or 'image').replace('\\', '/').split('/')[-1][:200]
    result, image = await run_prediction(file, conf)
    identifier = secrets.token_hex(16)
    result.update(id=identifier, created_at=datetime.now(timezone.utc).isoformat(),
                  face=face, filename=filename, source='manual_face', conf=conf,
                  image_url=f'/api/inspections/{identifier}/image',
                  conclusion=(f"AI hỗ trợ phát hiện {result['count']} vùng nghi vấn. Đánh giá sơ bộ theo mức "
                              f"{cleanliness.TARGET_STANDARD}: {result['assessment']['verdict_label']}. Người kiểm tra "
                              "phải xác nhận tại hiện trường; đây không phải chứng nhận vệ sinh hoặc chứng nhận tình trạng hầm tàu."))
    return await run_in_threadpool(domain.save_inspection, request.state.username, result, image,
                                   hold_snapshot, calibration_data, baseline_id)


@app.get('/api/inspections')
def inspections(request: Request):
    return {'inspections': get_store().history(request.state.username)}


def inspection_record(request, identifier):
    if len(identifier) != 32 or any(c not in '0123456789abcdef' for c in identifier):
        raise HTTPException(404, 'Không tìm thấy lần kiểm tra')
    found = get_store().get(request.state.username, identifier)
    if not found:
        raise HTTPException(404, 'Không tìm thấy lần kiểm tra')
    return found


@app.get('/api/inspections/{identifier}')
def inspection(request: Request, identifier: str):
    return inspection_record(request, identifier)[0]


@app.get('/api/inspections/{identifier}/image')
def inspection_image(request: Request, identifier: str):
    return Response(inspection_record(request, identifier)[1], media_type='image/jpeg')


def lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('8.8.8.8', 80))
            return sock.getsockname()[0]
    except Exception:
        return '127.0.0.1'


def main():
    parser = argparse.ArgumentParser(description='Hệ thống hỗ trợ kiểm tra vệ sinh hầm hàng')
    parser.add_argument('--port', type=int, default=8001)
    parser.add_argument('--host', default='127.0.0.1',
                        help='Mặc định chỉ mở trên máy này. Dùng 0.0.0.0 để mở trong LAN (nên đặt sau proxy HTTPS).')
    parser.add_argument('--model', default='', help='Đường dẫn .pt; mặc định lấy mục default trong models.json')
    parser.add_argument('--imgsz', type=int, default=None, help='Kích thước suy luận; mặc định theo trọng số (640)')
    parser.add_argument('--tiling', choices=('auto', 'on', 'off'), default='auto',
                        help='Chia ô ảnh lớn để giữ lỗi nhỏ; auto chỉ chia khi cạnh dài > 3 x imgsz')
    parser.add_argument('--tile-size', type=int, default=None, help='Cạnh ô (px); mặc định 2 x imgsz')
    args = parser.parse_args()
    _config.update(imgsz=args.imgsz, tiling=args.tiling, tile_size=args.tile_size)
    get_store()
    model_path = Path(args.model) if args.model else find_model()
    if model_path and model_path.exists():
        load_model(model_path)
        if _state['model'] is None:
            print(f'CẢNH BÁO: không nạp được {model_path}: {_state["error"]}')
    else:
        _state['error'] = 'không tìm thấy trọng số; kiểm tra models.json hoặc --model'
        print('CẢNH BÁO: ' + _state['error'])
    print(f'Mở trên máy tính: http://localhost:{args.port}')
    if args.host not in ('127.0.0.1', 'localhost'):
        print(f'Mở trong mạng LAN: http://{lan_ip()}:{args.port} (HTTP không mã hóa; nên dùng proxy HTTPS)')
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


from inspection_domain import install_routes
install_routes(app, get_store)


if __name__ == '__main__':
    main()
