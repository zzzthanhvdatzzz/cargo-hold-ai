# Inspection API V2

All `/api/*` routes below require the existing HttpOnly, SameSite=Strict session cookie. Login and health remain public. State-changing requests enforce same-origin checks; requests without browser Origin headers remain usable by local command-line clients. No CORS access is enabled. JSON errors use `{"detail":"..."}`; 401 unauthenticated, 404 missing/other-owner object, 409 incompatible context/revision, 422 invalid domain input, 503 model unavailable. No prediction is fabricated. Existing V1 inspections and credentials are preserved.

## Authentication and private storage

- `POST /api/login` JSON `{username,password}` → `{user:{username}}`.
- `GET /api/session` → `{user:{username}}` or 401.
- `POST /api/logout` → `{ok:true}`; persisted session revoked.
- Default generated administrator credential: `.cargo_private/ADMIN_LOGIN.txt`, mode 0600; private directory 0700. Do not publish or commit its contents. Idempotent initialization: `python3 auth_store.py --init-admin`.
- SQLite persists PBKDF2 password hashes, SHA256 session-token hashes with 12-hour expiry, rate-limit attempts, inspection JSON/images, and owner-isolated domain entities. Login limit: ten attempts per client IP per five minutes. HTTPS enables Secure cookies.

## Vessel and hold management

`GET /api/vessels` → `{vessels:[vessel]}`. A vessel contains `id,name,type,created_at,updated_at,holds:[hold]`.

`POST /api/vessels` JSON `{name,type?}` → vessel. `PUT /api/vessels/{id}` accepts partial name/type. Name is required for create, nonempty, max 200; optional type max 120.

`POST /api/vessels/{id}/holds` and `PUT /api/holds/{id}` accept:

```json
{"name":"Hầm 1","position":"Fore","length":20,"width":10,"height":5,
 "declared_area":190,"declared_volume":950,
 "faces":{"floor":{"width":10,"height":20}}}
```

Only name is mandatory on create. PUT is partial, including partial face dimensions. Unknown keys are rejected. Dimensions and declared measurements can be null (unknown); finite positive dimensions 0.001–10000 metres, declared area/volume 0.001–1e12. Never infer unentered geometry. Every hold includes all five faces (`floor,fore,aft,port,starboard`) with nullable width/height, plus:

- `id,vessel_id,name,position,length,width,height,created_at,updated_at,map_revision`.
- `computed_area = length × width` (floor footprint, not total hull surface), `computed_volume = length × width × height`, null when required dimensions are unknown.
- `declared_area,declared_volume`; effective `area,volume` prefer declared values.
- `area_source,volume_source`: `declared | rectangular_estimate | unknown`. `measure_source` is a convenience aggregate preferring declared, then rectangular_estimate, then unknown.
- Existing geometry edits (overall or per-face dimensions) increment the whole-hold `map_revision`. Name, position and declared measurement changes do not. Initial revision is 1, including when initial dimensions are supplied.

The schematic UV maps are not measured hull geometry and do not certify coating condition.

## Inspection capture, history and image

`POST /api/inspections` multipart fields:

| Field | Contract |
|---|---|
| file | Required decodable image, max 20 MiB, max 25 million pixels and 16384 pixels on each axis |
| conf | Finite 0–1; default 0.25 |
| face | Required `floor | fore | aft | port | starboard` |
| hold_id | Optional owned hold id; required for calibration/location workflows |
| calibration | Optional JSON string, max 8192 chars, four landmark pairs as below |
| baseline_id | Optional prior inspection of same owner, hold, face and current map revision |

```json
{"image_points":[[0,0],[100,0],[100,80],[0,80]],
 "map_points":[[0,0],[1,0],[1,1],[0,1]]}
```

Image points are pixel coordinates in the **EXIF-oriented image**, matching browser natural dimensions. Maps are normalized UV coordinates in [0,1]. Corresponding landmarks must be ordered around convex quadrilaterals; duplicate/collinear/crossing/out-of-bounds/singular calibrations are rejected. Standard-library homography maps each bounding-box center only inside the landmark polygon; no extrapolation. Insufficient coverage leaves the detection location null. Calibration landmarks and inspection-time hold snapshot are retained. A concurrent geometry edit during inference aborts the save with 409.

Full inspection response:

```text
{id,created_at,face,filename,source:"manual_face",conf,width,height,model,
 count,conclusion,image_url,hold_id,map_revision,hold_snapshot,calibration,rescan,
 detections:[{id,cls,label_vi,conf,box:[x1,y1,x2,y2],areaPct,severity,
              location:null|{u,v,source:"calibration"|"manual"},location_id:null|id}]}
```

`conclusion` explicitly identifies AI decision support, not certification. Box `areaPct` describes image-box fraction, not measured damage surface area. `model` is persisted provenance. Stable detection IDs are zero-based indices. Without a hold, V1 capture still works; V2 fields are null and no location can be assigned.

- `GET /api/inspections` → `{inspections:[summary]}` newest first; summary includes all fields except detections (including snapshots/rescan metadata).
- `GET /api/inspections/{id}` → full record.
- `GET /api/inspections/{id}/image` → authenticated, normalized EXIF-oriented JPEG.
- `POST /api/predict` remains available with file/conf but does not save a record.
- `GET /api/models` and `POST /api/model` remain protected. A failed model load clears stale inference state and returns 503.

## Locations and manual correction

- `GET /api/locations?hold_id=&face=` → `{locations:[summary]}`.
- `GET /api/locations/{id}` → summary plus `findings` and `events`.
- Summary: `id,hold_id,face,map_revision,u,v,cls,status,created_at,updated_at`.
- Finding: `inspection_id,detection_id,created_at,cls,label_vi,conf,image_url,location`.
- `POST /api/inspections/{id}/detections/{index}/location` JSON `{u,v}` → updated full inspection. Finite numeric UV 0–1 only. Assignment uses the inspection's original revision, never reinterprets old coordinates against new geometry.

Automatic association requires same hold, face, map revision and class, Euclidean UV distance ≤0.03, and exactly one eligible candidate. Each location can receive at most one detection from an inspection. Multiple nearby candidates create a new location rather than silently choosing one. These are review-support heuristics, not physical identity guarantees. Metric proximity is not claimed.

Manual correction removes the old finding link, records a `location_reassignment` audit event on the old location, and attaches the corrected evidence. Empty old locations remain retrievable for audit but are excluded from lists, matching and statistics. Coordinates on a location are its original anchor; each finding retains its own coordinates.

## Treatment and rescans

`POST /api/locations/{id}/events` JSON:

```json
{"status":"treated","note":"Đã xử lý; chờ kiểm tra lại","inspection_id":"optional evidence id"}
```

Returns updated full location. Status must be `open | treated | confirmed_clean`; note is nonempty, max 2000. Events have `id,status,note,inspection_id,created_at,type`; explicit reviews have type `user_review`. If evidence is supplied, it must have the same hold/face/revision and either observe that location or be a rescan whose immutable baseline locations include it. No evidence image is fabricated. Confirmation is an explicit user assertion, not an AI certificate.

A baseline capture produces:

```text
rescan:{baseline_id,baseline_location_ids:[id],status:"pending_review",
        matched_location_ids:[id],not_observed_location_ids:[id]}
```

Baseline location IDs are snapshotted on save. Later baseline manual edits do not rewrite the comparison. Manual edits to the rescan recompute its observed intersection against that snapshot. Not-observed does **not** mean clean: coverage, occlusion, confidence and lighting can differ. AI never marks a location treated or clean. A fresh finding at a previously confirmed-clean location conservatively reopens it (`open`) with an `ai_review_required` event and note “AI tái phát hiện, cần xác minh”; this requests review, not an unsafe-condition certificate. Treated locations remain treated pending explicit review. Rescan status stays pending_review; treatment state is tracked on locations, not inferred as a whole-scan pass/fail.

## Statistics

`GET /api/statistics?hold_id=&face=&start=&end=` →

```text
{inspection_count,detection_count,location_count,
 status_counts:{open,treated,confirmed_clean},
 by_face:{floor,fore,aft,port,starboard},inspections_by_face:{floor,fore,aft,port,starboard},by_class:{class_name:count},
 recurring_locations:[{id,hold_id,face,u,v,map_revision,cls,updated_at,occurrence_count}]}
```

Start/end are inclusive ISO8601 timestamps with timezone. `by_face` and `by_class` count detections; `inspections_by_face` counts inspections. Recurring locations include only locations observed in at least two distinct filtered inspections, sorted by distinct inspection count descending. A location's status is its **current** explicit status, not reconstructed historical status. With a time filter, only locations having findings in matching inspections enter status/location counts; without one all nonempty hold/face locations enter. Filters do not expose another owner's data.

## Verification and operational limitations

Run without starting a production server:

```sh
/tmp/cargo-v2-api-venv/bin/python -m pytest -q tests/test_inspection_api.py tests/test_domain_api.py
```

Tests use temporary SQLite and mocked model outputs, never YOLO inference or production credentials. Coverage includes authentication, origin/rate limits, validation, ownership, persistence, calibration degeneracy/perspective, EXIF orientation, map revision races, manual corrections, rescan absence, linked evidence, immutable baseline snapshots and date-filtered statistics.

No new runtime dependencies beyond existing FastAPI/Pillow/multipart and stdlib. History/statistics currently read owner records without pagination, and normalized images remain in SQLite indefinitely. Add retention/backups and pagination for sustained production loads. Configure a reverse-proxy total body cap because multipart parsing may spool before the per-file read limit. For public deployment use HTTPS and appropriate trusted-proxy configuration; IP rate limiting is not distributed. Coordinate matching cannot replace surveying or verified landmarks; each face is a planar schematic and geometry is unknown until entered. Existing older records without hold/location metadata remain viewable but are not retroactively assigned geometry.
