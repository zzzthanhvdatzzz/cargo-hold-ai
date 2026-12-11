# Bản đồ hầm hàng 3D và vị trí kiểm tra

## Mở

Từ thư mục gốc dự án, dùng môi trường có phụ thuộc máy chủ:

```bash
source .venv/bin/activate
python server.py --port 8001
```

Mở **http://localhost:8001**, đăng nhập rồi chọn tàu/hầm. Trình xem riêng ở **http://localhost:8001/hold3d/** chỉ minh họa khi không nhận ngữ cảnh từ dashboard. Không mở bằng `file://`; cần HTTP, import maps và WebGL. Three.js 0.160.1 được lưu cục bộ, không cần CDN.

Xem [quy trình đầy đủ](<README_DASHBOARD.md>) để khai báo tàu, hầm, hiệu chuẩn ảnh, quét, lưu tọa độ và xác nhận xử lý.

## Hình học và thao tác

Mô hình là bao hình chữ nhật **sơ đồ**, lấy tỷ lệ dài/rộng/cao khai báo khi đủ dữ liệu. Kích thước thiếu được minh họa, không biến thành số đo của tàu thật. Năm bản đồ phẳng: đáy, vách trước, vách sau, mạn trái, mạn phải. Không giả lập kết cấu chân vát hoặc mặt cong thành mặt phẳng đã khảo sát.

- Nhấn một mặt hoặc nút tên mặt: tự đưa về chính diện và vừa khung.
- Nhấn vị trí phát hiện: tập trung đúng mặt/điểm và mở bằng chứng trong dashboard.
- Có thể kéo để xoay, cuộn/chụm để zoom, chuột phải kéo để dịch. Dùng phối cảnh để xem tổng thể các mặt và điểm đã định vị.
- Điểm lấy từ hồ sơ thực đã lưu, không sinh điểm trang trí. Trạng thái: còn tồn tại, đã xử lý chờ kiểm tra, xác nhận sạch. Xác nhận sạch chỉ do người kiểm tra; tái phát hiện có thể mở lại để đối chiếu.
- Trình xem trong chi tiết là chỉ đọc, hiển thị vị trí của phát hiện theo **ảnh chụp bản đồ lịch sử**; không sửa tọa độ bằng thao tác xoay 3D.

## Quy ước tọa độ

Mỗi mặt có u,v trong [0,1], u tăng từ trái sang phải và v từ dưới lên khi xem chính diện từ bên trong hầm. Đáy xem từ trên xuống, mép trên bản đồ là phía trước tàu. Trục mô hình: x dương sang mạn phải, y hướng lên, z dương về phía sau.

| Mặt | Ánh xạ u,v vào bao hình |
|---|---|
| Đáy | x=(u−0,5)×rộng; y=0; z=(0,5−v)×dài |
| Trước | x=(u−0,5)×rộng; y=v×cao; z=−dài/2 |
| Sau | x=(0,5−u)×rộng; y=v×cao; z=dài/2 |
| Trái | x=−rộng/2; y=v×cao; z=(0,5−u)×dài |
| Phải | x=rộng/2; y=v×cao; z=(u−0,5)×dài |

Kích thước mặt khai báo riêng ưu tiên hơn kích thước suy từ bao hình khi hiển thị tọa độ mét. Đổi kích thước/bản đồ tạo phiên bản mới; không hiển thị vị trí phiên bản cũ như thể đã được đo lại trên hầm hiện tại.

## Giao tiếp dashboard

Thông điệp được kiểm tra **same-origin và đúng cửa sổ cha/iframe**:

- Cha gửi `cargo:context` với hầm và danh sách marker `{id,face,u,v,status,label}`.
- Cha gửi `cargo:face` với `{face,focus}` và `cargo:focus-marker` với `{id}`.
- Viewer gửi `cargo:ready`, `cargo:select-face` hoặc `cargo:select-marker`.

Không coi thông điệp client là bằng chứng quyền truy cập hoặc số đo thật. API vẫn kiểm tra tài khoản sở hữu dữ liệu.

## Giới hạn

Điểm hiệu chuẩn là tâm khung AI chiếu qua 4 mốc cùng mặt phẳng; điểm thủ công do người dùng xác nhận. Đây **không phải định vị flycam tự động**, không SLAM hoặc tái tạo 3D từ ảnh đơn. Phải đo/đối chiếu mốc đúng ngoài hiện trường, xử lý méo camera và chuẩn bị bản đồ riêng cho kết cấu khác hình hộp. Không dùng sơ đồ này để điều hướng, đo kiểm chính xác hoặc chứng nhận an toàn.

## Mã nguồn và kiểm thử

- [HTML viewer](<hold3d/index.html>), [logic 3D](<hold3d/viewer.js>), [giấy phép Three.js](<hold3d/vendor/LICENSE>).
- [Dashboard](<dashboard/index.html>), [máy chủ](<../../server.py>).
- [Kiểm tra tĩnh](<test_hold3d.py>) và [kiểm tra tọa độ/góc nhìn](<../../tests/test_viewer_mapping.mjs>).

```bash
python3 CargoHold_AI_Project/code/test_hold3d.py
node tests/test_viewer_mapping.mjs
python tests/test_dashboard_v2_browser.py
```

Kiểm thử trình duyệt dùng API/SQLite tạm và suy luận giả, không thay thế kiểm định mô hình nhận diện hoặc độ chính xác tọa độ ngoài thực địa.
