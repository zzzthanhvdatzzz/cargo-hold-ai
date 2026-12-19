"""Owner-isolated hold maps, calibrated findings and explicit treatment history.

Rectangular maps are schematic UV coordinate systems, not measured hull geometry.
All writes use SQLite transactions; existing inspection rows remain compatible.
"""
import json
import math
import re
import secrets
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from fastapi import File, Form, HTTPException, Request, UploadFile
from starlette.concurrency import run_in_threadpool

import ai_config
import cleanliness
import report_ai
import ship_ai
from ship_importer import MAX_SHIP_UPLOAD, import_ship_model, import_ship_spec

FACES = ('floor', 'fore', 'aft', 'port', 'starboard')
STATUSES = ('open', 'treated', 'confirmed_clean')
# Findings of the same class closer than this are merged into one tracked location.
TOLERANCE_M = 0.5
# Fallback in normalised map units when the face has no declared size in metres.
TOLERANCE = .03
SLUG_RE = re.compile(r'^[a-zA-Z0-9_-]{1,80}$')
SHIPS_DIR = Path(__file__).resolve().parent / 'CargoHold_AI_Project/code/hold3d/assets/ships'


def slug(value):
    if value is None or value == '':
        return ''
    if not isinstance(value, str) or not SLUG_RE.fullmatch(value.strip()):
        fail('Mã mẫu 3D chỉ gồm chữ, số, dấu gạch dưới hoặc gạch ngang')
    return value.strip()


def discover_ship_models(ships_dir: Path = SHIPS_DIR):
    models = []
    if ships_dir.is_dir():
        for manifest_path in sorted(ships_dir.glob('*/manifest.json')):
            try:
                data = json.loads(manifest_path.read_text(encoding='utf-8'))
            except (OSError, ValueError):
                continue
            model_id = manifest_path.parent.name
            if not SLUG_RE.fullmatch(model_id):
                continue
            model_file = data.get('model_file', 'model.glb')
            if not (manifest_path.parent / model_file).is_file():
                continue
            cargo_file = data.get('model_with_cargo_file')
            has_cargo = bool(cargo_file and (manifest_path.parent / cargo_file).is_file())
            models.append({
                'id': model_id,
                'name': data.get('name') or data.get('vessel', {}).get('name') or model_id,
                'vessel_type': data.get('vessel_type', ''),
                'model_url': f'/hold3d/assets/ships/{model_id}/{model_file}',
                'model_with_cargo_url': f'/hold3d/assets/ships/{model_id}/{cargo_file}' if has_cargo else None,
                'manifest_url': f'/hold3d/assets/ships/{model_id}/manifest.json',
                'hold_count': len(data.get('holds', [])),
                'vessel': data.get('vessel', {}),
                'holds': data.get('holds', []),
                'x_range': data.get('x_range', [-90.0, 95.0]),
                'cutaway_zone': data.get('cutaway_zone'),
                'cameras': data.get('cameras', {}),
            })
    return {'models': models}


def now():
    return datetime.now(timezone.utc).isoformat()


def fail(message, code=422):
    raise HTTPException(code, message)


def number(value, low=0, high=1):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        fail('Số hữu hạn nằm ngoài giới hạn cho phép')
    return float(value)


def text(value, limit=200, empty=False):
    if not isinstance(value, str) or len(value) > limit or (not empty and not value.strip()):
        fail('Văn bản không hợp lệ')
    return value.strip()


def fields(data, allowed, required=()):
    if not isinstance(data, dict) or set(data) - set(allowed) or set(required) - set(data):
        fail('Trường dữ liệu không hợp lệ')


def timestamp(value):
    try:
        result = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if result.tzinfo is None:
            fail('Thời gian cần múi giờ')
        return result.astimezone(timezone.utc)
    except (ValueError, AttributeError, TypeError):
        fail('Thời gian ISO8601 không hợp lệ')


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def quad(points):
    if not isinstance(points, list) or len(points) != 4:
        fail('Cần đúng bốn cặp mốc theo thứ tự quanh biên')
    for p in points:
        if not isinstance(p, list) or len(p) != 2:
            fail('Cặp mốc không hợp lệ')
        number(p[0]); number(p[1])
    if any(abs(cross(*triple)) < 1e-6 for triple in combinations(points, 3)):
        fail('Mốc trùng hoặc thẳng hàng')
    turns = [cross(points[i], points[(i+1)%4], points[(i+2)%4]) for i in range(4)]
    if not (all(v > 0 for v in turns) or all(v < 0 for v in turns)):
        fail('Bốn mốc phải tạo tứ giác lồi, không giao nhau')


def calibration_matrix(data, width, height):
    fields(data, ('image_points', 'map_points'), ('image_points', 'map_points'))
    image = data['image_points']
    if not isinstance(image, list) or len(image) != 4:
        fail('Cần bốn mốc ảnh')
    normalized = []
    for point in image:
        if not isinstance(point, list) or len(point) != 2:
            fail('Mốc ảnh không hợp lệ')
        normalized.append([number(point[0], 0, width)/width, number(point[1], 0, height)/height])
    mapped = data['map_points']
    quad(normalized); quad(mapped)
    rows = []
    for (x, y), (u, v) in zip(normalized, mapped):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y,u], [0,0,0,x,y,1,-v*x,-v*y,v]])
    for col in range(8):
        pivot = max(range(col, 8), key=lambda i: abs(rows[i][col]))
        if abs(rows[pivot][col]) < 1e-10:
            fail('Hiệu chuẩn suy biến')
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [v/scale for v in rows[col]]
        for i in range(8):
            if i != col:
                scale = rows[i][col]
                rows[i] = [a-scale*b for a,b in zip(rows[i], rows[col])]
    matrix = [row[8] for row in rows] + [1.]
    denominators = [matrix[6]*x + matrix[7]*y + 1 for x,y in normalized]
    if min(denominators) <= 1e-8 <= max(denominators) or any(abs(v) < 1e-8 for v in denominators):
        fail('Phép chiếu không ổn định')
    return matrix, normalized


def project(matrix, polygon, x, y):
    turns = [cross(polygon[i], polygon[(i+1)%4], (x,y)) for i in range(4)]
    if not (all(t >= -1e-8 for t in turns) or all(t <= 1e-8 for t in turns)):
        return None  # Never extrapolate outside the landmark coverage.
    a,b,c,d,e,f,g,h,_ = matrix
    denominator = g*x+h*y+1
    if abs(denominator) < 1e-8:
        return None
    u,v = (a*x+b*y+c)/denominator, (d*x+e*y+f)/denominator
    if not (math.isfinite(u) and math.isfinite(v) and 0 <= u <= 1 and 0 <= v <= 1):
        return None
    return {'u': u, 'v': v, 'source': 'calibration'}


def project_shape(matrix, polygon, shape):
    """Clip a normalised image polygon to the landmark quad and map it to face (u, v)."""
    clipped = cleanliness.clip_convex(shape, polygon)
    if len(clipped) < 3:
        return None
    a,b,c,d,e,f,g,h,_ = matrix
    mapped = []
    for x, y in clipped:
        denominator = g*x+h*y+1
        if abs(denominator) < 1e-8:
            return None
        u, v = (a*x+b*y+c)/denominator, (d*x+e*y+f)/denominator
        if not (math.isfinite(u) and math.isfinite(v)):
            return None
        mapped.append([round(min(1.0, max(0.0, u)), 5), round(min(1.0, max(0.0, v)), 5)])
    return mapped if cleanliness.polygon_area(mapped) > 0 else None


class Domain:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS domain_entities(
                kind TEXT NOT NULL, id TEXT PRIMARY KEY, owner TEXT NOT NULL, body TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS domain_owner_kind ON domain_entities(owner,kind);''')

    def get(self, db, owner, kind, identifier):
        row = db.execute('SELECT body FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner,kind,identifier)).fetchone()
        if not row:
            fail('Không tìm thấy dữ liệu', 404)
        return json.loads(row[0])

    def all(self, db, owner, kind):
        return [json.loads(r[0]) for r in db.execute('SELECT body FROM domain_entities WHERE owner=? AND kind=? ORDER BY rowid', (owner,kind))]

    def put(self, db, owner, kind, item):
        db.execute('INSERT INTO domain_entities VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET body=excluded.body WHERE domain_entities.owner=excluded.owner AND domain_entities.kind=excluded.kind',
                   (kind,item['id'],owner,json.dumps(item, ensure_ascii=False, allow_nan=False)))

    def record(self, db, owner, identifier):
        if not isinstance(identifier, str) or len(identifier) != 32:
            fail('Mã lần kiểm tra không hợp lệ',404)
        row = db.execute('SELECT record FROM inspections WHERE username=? AND id=?', (owner,identifier)).fetchone()
        if not row:
            fail('Không tìm thấy lần kiểm tra', 404)
        return json.loads(row[0])

    def vessels(self, owner):
        with self.store.connect() as db:
            holds = self.all(db,owner,'hold')
            return {'vessels': [dict(v, holds=[h for h in holds if h['vessel_id']==v['id']]) for v in self.all(db,owner,'vessel')]}

    def vessel(self, owner, data, identifier=None):
        fields(data, ('name','type','model_id'), () if identifier else ('name',))
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            item = self.get(db,owner,'vessel',identifier) if identifier else {'id':secrets.token_hex(16), 'type':'', 'model_id':'', 'created_at':now()}
            item.setdefault('model_id', '')
            if 'name' in data:
                item['name'] = text(data['name'])
            if 'type' in data:
                item['type'] = text(data['type'],120,empty=True)
            if 'model_id' in data:
                item['model_id'] = slug(data['model_id'])
            item['updated_at'] = now()
            self.put(db,owner,'vessel',item)
            return dict(item, holds=[h for h in self.all(db,owner,'hold') if h['vessel_id']==item['id']])

    def hold(self, owner, data, vessel_id=None, identifier=None):
        fields(data, ('name','position','length','width','height','faces','declared_area','declared_volume','model_hold_node','face_presets'), () if identifier else ('name',))
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if identifier:
                item = self.get(db,owner,'hold',identifier)
                item.setdefault('model_hold_node', '')
                item.setdefault('face_presets', {})
            else:
                self.get(db,owner,'vessel',vessel_id)
                item = dict(id=secrets.token_hex(16),vessel_id=vessel_id,name='',position='',length=None,width=None,height=None,
                            declared_area=None,declared_volume=None,model_hold_node='',face_presets={},
                            faces={f:dict(width=None,height=None) for f in FACES}, map_revision=1,created_at=now())
            old_map = json.dumps([item[k] for k in ('length','width','height','faces')],sort_keys=True)
            for key in ('name','position'):
                if key in data:
                    item[key] = text(data[key], empty=key=='position')
            if 'model_hold_node' in data:
                item['model_hold_node'] = slug(data['model_hold_node'])
            if 'face_presets' in data:
                if not isinstance(data['face_presets'], dict):
                    fail('Cấu hình mốc cố định không hợp lệ')
                for fkey, pval in data['face_presets'].items():
                    if fkey not in FACES:
                        fail('Mặt hầm không hợp lệ')
                    if pval is None:
                        item['face_presets'].pop(fkey, None)
                    else:
                        item['face_presets'][fkey] = self._validate_face_preset(pval)
            for key in ('length','width','height','declared_area','declared_volume'):
                if key in data:
                    item[key] = None if data[key] is None else number(data[key], .001, 1e12 if key.startswith('declared_') else 10000)
            if 'faces' in data:
                fields(data['faces'], FACES)
                for face, dimensions in data['faces'].items():
                    fields(dimensions, ('width','height'))
                    for key,value in dimensions.items():
                        item['faces'][face][key] = None if value is None else number(value,.001,10000)
            if identifier and old_map != json.dumps([item[k] for k in ('length','width','height','faces')],sort_keys=True):
                item['map_revision'] += 1
            l,w,h = item['length'],item['width'],item['height']
            item.update(computed_area=l*w if l and w else None,computed_volume=l*w*h if l and w and h else None,updated_at=now())
            for key in ('area','volume'):
                declared, computed = item.get('declared_'+key),item['computed_'+key]
                item[key] = declared if declared is not None else computed
                item[key+'_source'] = 'declared' if declared is not None else 'rectangular_estimate' if computed is not None else 'unknown'
            item['measure_source'] = 'declared' if 'declared' in (item['area_source'],item['volume_source']) else 'rectangular_estimate' if 'rectangular_estimate' in (item['area_source'],item['volume_source']) else 'unknown'
            self.put(db,owner,'hold',item)
            return item

    def _validate_face_preset(self, data):
        fields(data, ('label', 'norm_image_points', 'map_points'), ('norm_image_points', 'map_points'))
        norm_pts = [[number(p[0]), number(p[1])] for p in data['norm_image_points']] if isinstance(data.get('norm_image_points'), list) and len(data['norm_image_points']) == 4 and all(isinstance(p, list) and len(p) == 2 for p in data['norm_image_points']) else fail('Cần đúng bốn mốc ảnh chuẩn hóa')
        map_pts = [[number(p[0]), number(p[1])] for p in data['map_points']] if isinstance(data.get('map_points'), list) and len(data['map_points']) == 4 and all(isinstance(p, list) and len(p) == 2 for p in data['map_points']) else fail('Cần đúng bốn mốc bản đồ')
        # Verify convex non-degenerate homography on unit image
        calibration_matrix({'image_points': norm_pts, 'map_points': map_pts}, 1.0, 1.0)
        label = text(data.get('label', 'Vị trí chụp cố định'), 120, empty=True) or 'Vị trí chụp cố định'
        return {'label': label, 'norm_image_points': norm_pts, 'map_points': map_pts, 'updated_at': now()}

    def save_face_preset(self, owner, hold_id, data):
        fields(data, ('face', 'label', 'norm_image_points', 'map_points'), ('face',))
        face = data['face']
        if face not in FACES:
            fail('Mặt hầm không hợp lệ')
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            item = self.get(db, owner, 'hold', hold_id)
            item.setdefault('face_presets', {})
            if 'norm_image_points' not in data and 'map_points' not in data:
                item['face_presets'].pop(face, None)
            else:
                preset = self._validate_face_preset({k: data[k] for k in ('label', 'norm_image_points', 'map_points') if k in data})
                item['face_presets'][face] = preset
            item['updated_at'] = now()
            self.put(db, owner, 'hold', item)
            return item

    def delete_hold(self, owner, hold_id):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            item = self.get(db, owner, 'hold', hold_id)
            deleted_locations = 0
            for loc in self.all(db, owner, 'location'):
                if loc.get('hold_id') == hold_id:
                    db.execute('DELETE FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner, 'location', loc['id']))
                    deleted_locations += 1
            deleted_inspections = db.execute('DELETE FROM inspections WHERE username=? AND hold_id=?', (owner, hold_id)).rowcount
            db.execute('DELETE FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner, 'hold', hold_id))
            return {'ok': True, 'deleted_hold_id': hold_id, 'vessel_id': item['vessel_id'],
                    'deleted_locations': deleted_locations, 'deleted_inspections': deleted_inspections}

    def delete_vessel(self, owner, vessel_id):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            self.get(db, owner, 'vessel', vessel_id)
            hold_ids = {h['id'] for h in self.all(db, owner, 'hold') if h.get('vessel_id') == vessel_id}
            deleted_locations = 0
            if hold_ids:
                for loc in self.all(db, owner, 'location'):
                    if loc.get('hold_id') in hold_ids:
                        db.execute('DELETE FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner, 'location', loc['id']))
                        deleted_locations += 1
                for hid in hold_ids:
                    db.execute('DELETE FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner, 'hold', hid))
            deleted_inspections = 0
            for hid in hold_ids:
                deleted_inspections += db.execute('DELETE FROM inspections WHERE username=? AND hold_id=?', (owner, hid)).rowcount
            db.execute('DELETE FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner, 'vessel', vessel_id))
            return {'ok': True, 'deleted_vessel_id': vessel_id, 'deleted_holds': len(hold_ids),
                    'deleted_locations': deleted_locations, 'deleted_inspections': deleted_inspections}

    def delete_inspection(self, owner, identifier):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            rec = self.record(db, owner, identifier)
            loc_ids = {d.get('location_id') for d in rec.get('detections', [])} - {None}
            for lid in loc_ids:
                row = db.execute('SELECT body FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner, 'location', lid)).fetchone()
                if not row:
                    continue
                loc = json.loads(row[0])
                loc['findings'] = [f for f in loc.get('findings', []) if f.get('inspection_id') != identifier]
                if not loc['findings']:
                    db.execute('DELETE FROM domain_entities WHERE owner=? AND kind=? AND id=?', (owner, 'location', lid))
                else:
                    loc['updated_at'] = now()
                    self.put(db, owner, 'location', loc)
            db.execute('DELETE FROM inspections WHERE username=? AND id=?', (owner, identifier))
            return {'ok': True, 'deleted_id': identifier}

    def delete_legacy_inspections(self, owner):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            deleted = db.execute("DELETE FROM inspections WHERE username=? AND (hold_id IS NULL OR hold_id='')", (owner,)).rowcount
            return {'ok': True, 'deleted_count': deleted}

    def validate_context(self, owner, hold_id, face, baseline_id):
        with self.store.connect() as db:
            hold = self.get(db,owner,'hold',hold_id) if hold_id else None
            if baseline_id:
                baseline = self.record(db,owner,baseline_id)
                if not hold or baseline.get('hold_id') != hold_id or baseline['face'] != face or baseline.get('map_revision') != hold['map_revision']:
                    fail('Lần kiểm tra gốc phải cùng hầm, mặt và phiên bản bản đồ',409)
            return hold

    def attach(self, db, owner, record, detection, location, used):
        width, height = cleanliness.face_dimensions(record.get('hold_snapshot'), record['face'])
        if width and height:
            def distance(p):
                return math.hypot((p['u']-location['u'])*width, (p['v']-location['v'])*height)
            limit = TOLERANCE_M
        else:
            def distance(p):
                return math.hypot(p['u']-location['u'], p['v']-location['v'])
            limit = TOLERANCE
        candidates = [p for p in self.all(db,owner,'location') if p['hold_id']==record['hold_id'] and p['face']==record['face']
                      and p['findings'] and p['map_revision']==record['map_revision'] and p['cls']==detection['cls'] and p['id'] not in used
                      and distance(p) <= limit]
        candidates.sort(key=lambda p:(distance(p),p['id']))
        # Ambiguous neighborhoods deliberately create a new location, not a silent merge.
        point = candidates[0] if len(candidates)==1 else dict(id=secrets.token_hex(16),hold_id=record['hold_id'],face=record['face'],
            map_revision=record['map_revision'],u=location['u'],v=location['v'],cls=detection['cls'],status='open',created_at=now(),findings=[],events=[])
        point['findings'].append(dict(inspection_id=record['id'],detection_id=detection['id'],created_at=record['created_at'],
                                      cls=detection['cls'],label_vi=detection.get('label_vi',detection['cls']),conf=detection['conf'],
                                      image_url=record['image_url'],location=dict(location)))
        point['updated_at'] = now()
        # New evidence after a clean assertion must be reviewed, never auto-certified.
        if point['status'] == 'confirmed_clean':
            point['status'] = 'open'
            point['events'].append(dict(id=secrets.token_hex(16),status='open',note='AI tái phát hiện, cần xác minh',
                inspection_id=record['id'],created_at=now(),type='ai_review_required'))
        self.put(db,owner,'location',point)
        used.add(point['id'])
        detection.update(location=location,location_id=point['id'])

    def rescan(self, db, owner, record):
        baseline_id = (record.get('rescan') or {}).get('baseline_id')
        if not baseline_id:
            return
        baseline = self.record(db,owner,baseline_id)
        previous = set(record['rescan'].get('baseline_location_ids', [d.get('location_id') for d in baseline['detections']])) - {None}
        observed = {d.get('location_id') for d in record['detections']} - {None}
        record['rescan'] = dict(baseline_id=baseline_id,baseline_location_ids=sorted(previous),status='pending_review',matched_location_ids=sorted(previous & observed),
                                not_observed_location_ids=sorted(previous-observed))

    def save_inspection(self, owner, record, image, hold_snapshot, calibration, baseline_id):
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            hold_id = hold_snapshot['id'] if hold_snapshot else None
            if hold_id:
                current = self.get(db,owner,'hold',hold_id)
                if current['map_revision'] != hold_snapshot['map_revision']:
                    fail('Bản đồ đã thay đổi trong khi suy luận; vui lòng thử lại',409)
            record.update(hold_id=hold_id,map_revision=hold_snapshot['map_revision'] if hold_snapshot else None,
                          hold_snapshot=hold_snapshot,calibration=calibration,rescan={'baseline_id':baseline_id} if baseline_id else None)
            matrix, polygon = calibration_matrix(calibration,record['width'],record['height']) if calibration is not None else (None,None)
            used = set()
            w, h = record['width'], record['height']
            for detection in record['detections']:
                detection.update(location=None,location_id=None)
                detection.pop('uv_polygon', None)
                if matrix:
                    shape = [[x/w, y/h] for x, y in cleanliness.detection_shape(detection)]
                    uv_shape = project_shape(matrix, polygon, shape)
                    if uv_shape:
                        detection['uv_polygon'] = uv_shape
                    cx, cy = cleanliness.shape_centroid(shape) if detection.get('polygon') else (
                        (shape[0][0]+shape[2][0])/2, (shape[0][1]+shape[2][1])/2)
                    location = project(matrix,polygon,cx,cy)
                    if location:
                        self.attach(db,owner,record,detection,location,used)
            if matrix and isinstance(record.get('assessment'), dict):
                face_w, face_h = cleanliness.face_dimensions(hold_snapshot, record['face'])
                inspected = project_shape(matrix, polygon, polygon)
                record['assessment']['area_m2'] = cleanliness.projected_areas(record['detections'], inspected, face_w, face_h)
            self.rescan(db,owner,record)
            db.execute('INSERT INTO inspections(id,username,record,image,hold_id,face,created_at) VALUES(?,?,?,?,?,?,?)',
                       (record['id'],owner,json.dumps(record,ensure_ascii=False,allow_nan=False),image,
                        hold_id,record.get('face'),record.get('created_at')))
        return record

    def locations(self, owner, hold_id=None, face=None):
        if face and face not in FACES:
            fail('Mặt hầm không hợp lệ')
        with self.store.connect() as db:
            if hold_id:
                self.get(db,owner,'hold',hold_id)
            return {'locations':[{k:v for k,v in p.items() if k not in ('findings','events')} for p in self.all(db,owner,'location')
                                 if p['findings'] and (not hold_id or p['hold_id']==hold_id) and (not face or p['face']==face)]}

    def location(self, owner, identifier):
        with self.store.connect() as db:
            return self.get(db,owner,'location',identifier)

    def assign(self, owner, identifier, idx, data):
        fields(data, ('u','v'), ('u','v'))
        location = dict(u=number(data['u']),v=number(data['v']),source='manual')
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            record = self.record(db,owner,identifier)
            if not record.get('hold_id'):
                fail('Lần kiểm tra chưa gắn hầm; không thể định vị',409)
            if idx < 0 or idx >= len(record['detections']):
                fail('Không tìm thấy phát hiện',404)
            detection = record['detections'][idx]
            old_id = detection.get('location_id')
            previous = detection.get('location')
            if old_id and previous and math.hypot(previous['u']-location['u'],previous['v']-location['v']) <= 1e-9:
                return record  # Idempotent retry must not churn identity, history or clean status.
            if old_id:
                old = self.get(db,owner,'location',old_id)
                old['findings'] = [f for f in old['findings'] if not(f['inspection_id']==identifier and f['detection_id']==idx)]
                old['events'].append(dict(id=secrets.token_hex(16),status=old['status'],note='Điều chỉnh vị trí thủ công; liên kết phát hiện trước đã gỡ.',inspection_id=identifier,created_at=now(),type='location_reassignment'))
                self.put(db,owner,'location',old)
            used = {d.get('location_id') for d in record['detections'] if d['id'] != idx} - {None}
            self.attach(db,owner,record,detection,location,used)
            self.rescan(db,owner,record)
            db.execute('UPDATE inspections SET record=? WHERE id=? AND username=?',(json.dumps(record,ensure_ascii=False),identifier,owner))
            return record

    def event(self, owner, identifier, data):
        fields(data, ('status','note','inspection_id'), ('status','note'))
        if data['status'] not in STATUSES:
            fail('Trạng thái không hợp lệ')
        note = text(data['note'],2000)
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            point = self.get(db,owner,'location',identifier)
            inspection_id = data.get('inspection_id')
            if inspection_id is not None and (not isinstance(inspection_id,str) or len(inspection_id)!=32):
                fail('Mã bằng chứng không hợp lệ')
            if inspection_id:
                record = self.record(db,owner,inspection_id)
                if record.get('hold_id') != point['hold_id'] or record['face'] != point['face'] or record.get('map_revision') != point['map_revision']:
                    fail('Bằng chứng phải cùng hầm, mặt và phiên bản bản đồ',409)
                observed = any(d.get('location_id') == identifier for d in record['detections'])
                baseline_locations = (record.get('rescan') or {}).get('baseline_location_ids', [])
                if not observed and identifier not in baseline_locations:
                    fail('Bằng chứng phải liên kết vị trí hoặc lần đối chiếu tương ứng',409)
            point['events'].append(dict(id=secrets.token_hex(16),status=data['status'],note=note,inspection_id=inspection_id,created_at=now(),type='user_review'))
            point.update(status=data['status'],updated_at=now())
            self.put(db,owner,'location',point)
            return point

    def statistics(self, owner, hold_id=None, face=None, start=None, end=None):
        if face and face not in FACES:
            fail('Mặt hầm không hợp lệ')
        lower,upper = timestamp(start) if start else None,timestamp(end) if end else None
        if lower and upper and lower > upper:
            fail('Khoảng thời gian không hợp lệ')
        with self.store.connect() as db:
            if hold_id:
                self.get(db,owner,'hold',hold_id)
            sql, params = 'SELECT record FROM inspections WHERE username=?', [owner]
            if hold_id:
                sql += ' AND hold_id=?'; params.append(hold_id)
            if face:
                sql += ' AND face=?'; params.append(face)
            records = [json.loads(r[0]) for r in db.execute(sql, params)]
            records = [r for r in records if (not lower or timestamp(r['created_at'])>=lower) and (not upper or timestamp(r['created_at'])<=upper)]
            ids = {r['id'] for r in records}
            points = [p for p in self.all(db,owner,'location') if p['findings'] and (not hold_id or p['hold_id']==hold_id) and (not face or p['face']==face)
                      and (not (lower or upper) or any(f['inspection_id'] in ids for f in p['findings']))]
            by_face = {f:0 for f in FACES}; inspections_by_face = {f:0 for f in FACES}; by_class = {}
            by_group = {g:0 for g in cleanliness.GROUPS}; verdicts = {'pass':0,'attention':0,'fail':0,'unassessed':0}
            for r in records:
                by_face[r['face']] += r['count']
                inspections_by_face[r['face']] += 1
                verdict = (r.get('assessment') or {}).get('verdict', 'unassessed')
                verdicts[verdict if verdict in verdicts else 'unassessed'] += 1
                for d in r['detections']:
                    by_class[d['cls']] = by_class.get(d['cls'],0)+1
                    group = d.get('group') or cleanliness.class_info(d['cls'])['group']
                    by_group[group] = by_group.get(group,0)+1
            recurring = []
            for point in points:
                count = len({f['inspection_id'] for f in point['findings'] if f['inspection_id'] in ids})
                if count >= 2:
                    recurring.append(dict({k:point[k] for k in ('id','hold_id','face','u','v','map_revision','cls','updated_at')},occurrence_count=count))
            recurring.sort(key=lambda p:(-p['occurrence_count'],p['id']))
            return dict(inspection_count=len(records),detection_count=sum(r['count'] for r in records),location_count=len(points),
                        status_counts={s:sum(p['status']==s for p in points) for s in STATUSES},by_face=by_face,inspections_by_face=inspections_by_face,by_class=by_class,
                        by_group=by_group,verdicts=verdicts,recurring_locations=recurring)


async def body(request):
    raw = bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw)>32768:
            fail('Yêu cầu quá lớn',413)
    try:
        return json.loads(raw)
    except (ValueError,UnicodeDecodeError):
        fail('JSON không hợp lệ')


def install_routes(app, get_store):
    def domain():
        return Domain(get_store())

    def ai_config_path() -> Path:
        return Path(get_store().directory) / 'ai_config.json'

    @app.get('/api/ai-config')
    async def get_ai_config(request: Request):
        config_path = ai_config_path()
        ollama_models = await run_in_threadpool(ship_ai._call_ollama_models, config_path)
        cfg = await run_in_threadpool(ai_config.get_public_config, ollama_models, config_path)
        active = await run_in_threadpool(ship_ai.ai_status, config_path, ollama_models)
        return {**cfg, 'active': active}

    @app.put('/api/ai-config')
    async def put_ai_config(request: Request):
        if getattr(request.state, 'role', '') != 'admin':
            raise HTTPException(403, 'Chỉ quản trị viên được thay đổi cấu hình AI dùng chung')
        data = await body(request)
        fields(data, ('provider', 'model', 'api_key', 'base_url', 'host', 'clear_key'))
        config_path = ai_config_path()
        await run_in_threadpool(ai_config.update_config, data, config_path)
        ollama_models = await run_in_threadpool(ship_ai._call_ollama_models, config_path)
        cfg = await run_in_threadpool(ai_config.get_public_config, ollama_models, config_path)
        active = await run_in_threadpool(ship_ai.ai_status, config_path, ollama_models)
        return {'ok': True, **cfg, 'active': active}

    @app.delete('/api/ai-config/keys/{provider}')
    async def delete_ai_config_key(provider: str, request: Request):
        if getattr(request.state, 'role', '') != 'admin':
            raise HTTPException(403, 'Chỉ quản trị viên được thay đổi cấu hình AI dùng chung')
        config_path = ai_config_path()
        await run_in_threadpool(ai_config.delete_provider_key, provider, config_path)
        ollama_models = await run_in_threadpool(ship_ai._call_ollama_models, config_path)
        cfg = await run_in_threadpool(ai_config.get_public_config, ollama_models, config_path)
        active = await run_in_threadpool(ship_ai.ai_status, config_path, ollama_models)
        return {'ok': True, **cfg, 'active': active}

    @app.post('/api/ai-config/test')
    async def test_ai_config(request: Request):
        if getattr(request.state, 'role', '') != 'admin':
            raise HTTPException(403, 'Chỉ quản trị viên được kiểm tra cấu hình AI dùng chung')
        data = await body(request)
        fields(data, ('provider', 'model', 'api_key', 'base_url', 'host'))
        return await run_in_threadpool(ship_ai.test_ai_connection, data, ai_config_path())

    @app.get('/api/ship-models')
    def ship_models(request: Request):
        return discover_ship_models()

    @app.get('/api/ship-models/ai-status')
    async def ship_model_ai_status(request: Request):
        return await run_in_threadpool(ship_ai.ai_status, ai_config_path())

    @app.post('/api/ship-models/ai-spec')
    async def ship_model_ai_spec(request: Request):
        if getattr(request.state, 'role', '') != 'admin':
            raise HTTPException(403, 'Chỉ quản trị viên được dùng AI tạo mô hình tàu 3D')
        data = await body(request)
        fields(data, ('prompt', 'build', 'provider'), ('prompt',))
        prompt = text(data['prompt'], limit=1000)
        build_now = bool(data.get('build', False))
        provider = data.get('provider')
        if provider is not None and not isinstance(provider, str):
            fail('provider không hợp lệ')
        ai_res = await run_in_threadpool(ship_ai.generate_ship_spec, prompt, SHIPS_DIR, provider, ai_config_path())
        if not build_now:
            return {
                'ok': True,
                'provider': ai_res['provider'],
                'label': ai_res['label'],
                'model': ai_res['model'],
                'spec': ai_res['spec'],
            }
        built = await run_in_threadpool(import_ship_spec, ai_res['normalized'], '', '', SHIPS_DIR)
        return {
            'ok': True,
            'provider': ai_res['provider'],
            'label': ai_res['label'],
            'ai_model': ai_res['model'],
            'spec': ai_res['spec'],
            'model': built,
            'models': discover_ship_models()['models'],
        }

    @app.post('/api/ship-models')
    async def upload_ship_model(
        request: Request,
        file: UploadFile | None = File(None),
        spec_json: str = Form(''),
        name: str = Form(''),
        vessel_type: str = Form(''),
    ):
        if getattr(request.state, 'role', '') != 'admin':
            raise HTTPException(403, 'Chỉ quản trị viên được thêm mô hình tàu 3D')
        if spec_json.strip():
            if len(spec_json) > 100_000:
                raise HTTPException(413, 'JSON thông số tàu quá lớn')
            try:
                parsed = json.loads(spec_json)
            except ValueError:
                raise HTTPException(422, 'Nội dung JSON thông số tàu không hợp lệ')
            model = await run_in_threadpool(import_ship_spec, parsed, name, vessel_type, SHIPS_DIR)
            return {'ok': True, 'model': model, 'models': discover_ship_models()['models']}
        if file is None:
            raise HTTPException(422, 'Chọn tệp (.json, .blend, .glb) hoặc dán nội dung JSON thông số tàu')
        try:
            raw = await file.read(MAX_SHIP_UPLOAD + 1)
        finally:
            await file.close()
        if len(raw) > MAX_SHIP_UPLOAD:
            raise HTTPException(413, 'Tệp mô hình vượt quá giới hạn 150 MB')
        model = await run_in_threadpool(import_ship_model, raw, file.filename or 'ship.blend', name, vessel_type, SHIPS_DIR)
        return {'ok': True, 'model': model, 'models': discover_ship_models()['models']}

    @app.get('/api/vessels')
    def vessels(request: Request):
        return domain().vessels(request.state.username)

    @app.post('/api/vessels')
    async def new_vessel(request: Request):
        return await run_in_threadpool(domain().vessel,request.state.username,await body(request))

    @app.put('/api/vessels/{identifier}')
    async def edit_vessel(identifier: str, request: Request):
        return await run_in_threadpool(domain().vessel,request.state.username,await body(request),identifier)

    @app.delete('/api/vessels/{identifier}')
    async def remove_vessel(identifier: str, request: Request):
        return await run_in_threadpool(domain().delete_vessel,request.state.username,identifier)

    @app.post('/api/vessels/{identifier}/holds')
    async def new_hold(identifier: str, request: Request):
        return await run_in_threadpool(domain().hold,request.state.username,await body(request),identifier)

    @app.put('/api/holds/{identifier}')
    async def edit_hold(identifier: str, request: Request):
        return await run_in_threadpool(domain().hold,request.state.username,await body(request),None,identifier)

    @app.delete('/api/holds/{identifier}')
    async def remove_hold(identifier: str, request: Request):
        return await run_in_threadpool(domain().delete_hold,request.state.username,identifier)

    @app.put('/api/holds/{identifier}/face-preset')
    async def save_hold_face_preset(identifier: str, request: Request):
        return await run_in_threadpool(domain().save_face_preset,request.state.username,identifier,await body(request))

    @app.get('/api/locations')
    def locations(request: Request, hold_id: str | None=None, face: str | None=None):
        return domain().locations(request.state.username,hold_id,face)

    @app.get('/api/locations/{identifier}')
    def location(identifier: str, request: Request):
        return domain().location(request.state.username,identifier)

    @app.delete('/api/inspections/legacy')
    async def remove_legacy_inspections(request: Request):
        return await run_in_threadpool(domain().delete_legacy_inspections,request.state.username)

    @app.delete('/api/inspections/{identifier}')
    async def remove_inspection(identifier: str, request: Request):
        return await run_in_threadpool(domain().delete_inspection,request.state.username,identifier)

    @app.post('/api/inspections/{identifier}/detections/{idx}/location')
    async def assign(identifier: str, idx: int, request: Request):
        return await run_in_threadpool(domain().assign,request.state.username,identifier,idx,await body(request))

    @app.post('/api/locations/{identifier}/events')
    async def event(identifier: str, request: Request):
        return await run_in_threadpool(domain().event,request.state.username,identifier,await body(request))

    @app.get('/api/statistics')
    def statistics(request: Request, hold_id: str | None=None, face: str | None=None, start: str | None=None, end: str | None=None):
        return domain().statistics(request.state.username,hold_id,face,start,end)

    @app.post('/api/statistics/ai-report')
    async def statistics_ai_report(request: Request):
        data = await body(request)
        fields(data, ('hold_id', 'face', 'start', 'end', 'style', 'inspection_id'), ())
        for key in ('hold_id', 'face', 'start', 'end', 'style', 'inspection_id'):
            val = data.get(key)
            if val is not None and not isinstance(val, str):
                fail('Trường dữ liệu không hợp lệ')
        return await run_in_threadpool(
            report_ai.generate_statistics_report,
            domain(),
            request.state.username,
            hold_id=data.get('hold_id'),
            face=data.get('face'),
            start=data.get('start'),
            end=data.get('end'),
            style=data.get('style') or 'detailed',
            inspection_id=data.get('inspection_id'),
        )
