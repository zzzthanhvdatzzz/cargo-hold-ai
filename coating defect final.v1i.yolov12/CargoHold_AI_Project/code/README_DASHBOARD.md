# Công cụ kiểm tra vệ sinh hầm hàng

## Khởi động

Từ thư mục gốc dự án, dùng môi trường Python có các phụ thuộc máy chủ. Với suy luận YOLO/PyTorch, khuyến nghị Python 3.11 hoặc 3.12 và phiên bản PyTorch hỗ trợ máy đang dùng (Python 3.15 có thể chưa có gói PyTorch phù hợp).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python auth_store.py --init-admin
python server.py --port 8001
```

Mở **http://localhost:8001**. Cổng 8000 trên máy từng được ứng dụng chấm công dùng; không dừng ứng dụng khác để giành cổng. Nếu cập nhật từ bản cũ, chỉ khởi động lại tiến trình CargoHold rồi tải lại mạnh bằng Cmd + Shift + R. Không mở HTML bằng `file://`.

Server tự nạp mô hình mặc định khai báo trong `models.json` (`CargoHold_AI_Project/best.pt`). Tài khoản admin có thể đổi sang mô hình khác trong danh sách đó tại **Kiểm tra → Model AI**, hoặc thêm `--model "đường/dẫn/best.pt"` vào lệnh khởi động. Trọng số không thuộc bài toán (ví dụ `yolo12n.pt` của COCO) bị từ chối. Không có trọng số thì không quét được; hệ thống không tạo phát hiện giả. Server mặc định chỉ mở trên máy này; thêm `--host 0.0.0.0` khi cần mở trong LAN.

Tên đăng nhập là **admin**, mật khẩu ban đầu trong [tệp thông tin đăng nhập](<../../.cargo_private/ADMIN_LOGIN.txt>). Chạy `--init-admin` lại không đổi mật khẩu đã có. Không chia sẻ tệp này hoặc cơ sở dữ liệu riêng. Phiên đăng nhập dùng cookie HttpOnly, SameSite=Strict, 12 giờ; Secure khi HTTPS. Triển khai mạng ngoài cần HTTPS, proxy giới hạn request và kiểm soát truy cập phù hợp.

## 1. Khai báo tàu và hầm

Màn hình **Tàu & hầm** cho phép thêm/cập nhật nhiều tàu, loại tàu và các hầm của mỗi tàu. Nhập tên, vị trí (trước/giữa/sau…), dài/rộng/cao và thông số từ hồ sơ nếu có. Bỏ trống dữ liệu chưa biết; giao diện hiện **Chưa khai báo**, không lấy hình minh họa làm số đo thật.

- Diện tích/dung tích khai báo lấy từ hồ sơ do người dùng nhập. Không có hồ sơ thì hệ thống có thể tính theo bao hình chữ nhật và ghi **ước tính**; không phải dung tích khảo sát của hầm có vách nghiêng/kết cấu bên trong.
- Có bản đồ riêng cho đáy, trước, sau, mạn trái, mạn phải. Có thể nhập kích thước phẳng cho từng mặt.
- Thay đổi kích thước/bản đồ tạo **phiên bản bản đồ mới**. Tọa độ và ảnh lịch sử giữ phiên bản cũ, không tự kéo giãn sang hầm vừa sửa.
- Mô hình 3D là **bao hình chữ nhật sơ đồ**, không phải mô hình kết cấu chính xác hoặc bản vẽ đăng kiểm. Cấu trúc khác hình hộp, tấm nghiêng, mặt cong cần chia bản đồ/đo đạc riêng trước khi sử dụng cho vị trí thực.

Tài khoản và các lần kiểm tra cũ được giữ lại. Hồ sơ cũ chưa có tàu/hầm vẫn xuất hiện trong lịch sử với nhãn riêng; không tự gán chúng vào hầm mới.

## 2. Quan sát và quét

1. Chọn tàu và hầm ở thanh trên. Mô hình lớn hiển thị ngay sau đăng nhập.
2. Nhấn một mặt hầm hoặc nút tên mặt để xem chính diện, vừa khung. Có thể xoay/phóng to như trước; về phối cảnh để xem toàn bộ các điểm.
3. Chọn ảnh JPEG/PNG/WEBP, tối đa 20 MB và 25 triệu điểm ảnh.
4. Nếu có mốc thực tế trên cùng mặt phẳng, chọn **Đối chiếu điểm mốc**. Nếu chưa đủ mốc, vẫn có thể quét nhưng phát hiện sẽ ghi **Chưa định vị**.
5. Nhấn **Quét & lưu kết quả**. Kết quả ảnh hiện bên phải; các vị trí đã định vị được đánh dấu trên 3D. Nhiều phát hiện trên cùng mặt được lưu riêng.
6. Nhấn một kết quả hoặc điểm để xem ảnh lớn, tọa độ, lịch sử và ghi nhận xử lý.

### Đối chiếu 4 mốc

- Chọn 4 điểm mốc không thẳng hàng theo thứ tự quanh một tứ giác trên ảnh. Nhập tọa độ u,v **đã biết** tương ứng trên bản đồ mặt hầm.
- Không dùng bốn góc ảnh làm mốc nếu chúng không trùng các mốc thực. Không có mốc thì không suy ra tọa độ thực chỉ từ ảnh.
- Máy chủ kiểm tra phép chiếu đồng nhất (homography). Tâm khung phát hiện được chiếu từ ảnh lên bản đồ; điểm ngoài bản đồ/không hợp lệ không được đặt giả lên hầm.
- u,v nằm trong [0,1], u tăng từ trái sang phải, v từ dưới lên trên ở góc nhìn chính diện. Với đáy hầm, phía trên bản đồ là phía trước tàu. Tọa độ mét chỉ hiện khi có kích thước mặt tương ứng.
- Hiệu chuẩn áp dụng cho **một mặt phẳng**, phụ thuộc độ đúng của mốc và méo camera; không có bảo đảm sai số đo đạc. Chưa có định vị flycam, SLAM hoặc tái tạo 3D tự động.

Có thể xác nhận thủ công tọa độ bằng cách nhấn bản đồ trong chi tiết hoặc nhập u,v chính xác, rồi **Lưu vị trí đã xác nhận**. Nguồn tọa độ được lưu để phân biệt thủ công và hiệu chuẩn.

## 3. Lịch sử vị trí và xử lý

Mỗi vị trí có mã riêng, gắn với **tàu/hầm → mặt → phiên bản bản đồ**. Lịch sử gồm các lần AI phát hiện kèm thumbnail ảnh, và ghi nhận của người kiểm tra:

- **Còn tồn tại / mở lại**.
- **Đã xử lý — chờ kiểm tra lại**.
- **Xác nhận sạch tại vị trí** (xác nhận thủ công, cần ghi chú/căn cứ).

Đây là nhật ký xác nhận, không phải chứng nhận an toàn hoặc quyết định nghiệm thu tự động. Định vị/ghép sai có thể làm lịch sử sai, vì vậy cần kiểm tra điểm mốc và ảnh trước khi xác nhận.

## 4. Quét lại sau vệ sinh

Chọn hồ sơ gốc trong **Kiểm tra lại sau xử lý**, chụp lại cùng vùng, đối chiếu lại các mốc rồi quét. Backend gợi ý liên kết theo khoảng cách tọa độ chuẩn hóa tối đa 0,03, cùng hầm, mặt, phiên bản và loại phát hiện. Đây là ngưỡng ghép gợi ý, không phải dung sai vị trí được chứng nhận.

Kết quả lưu hồ sơ gốc, các vị trí ghép được và các vị trí chưa quan sát lại. **Không phát hiện lại không tự chuyển sang “sạch”**: có thể do góc chụp, che khuất, ngưỡng AI hoặc chưa chụp hết vùng. Người kiểm tra phải đối chiếu và lưu xác nhận. Hồ sơ không định vị không đủ căn cứ đối chiếu tọa độ.

## 5. Thống kê và báo cáo

**Thống kê** có số lượt kiểm tra, lượt phát hiện, vị trí đã định vị, trạng thái xử lý, biểu đồ theo loại và theo mặt, cùng vị trí xuất hiện lặp lại. Bộ lọc dùng hầm đang chọn, khoảng ngày và mặt hầm; ngày theo múi giờ trình duyệt.

Số lượt phát hiện có thể chứa cùng một vết bẩn ở nhiều ảnh, không phải số vết bẩn duy nhất. Ghép vị trí chỉ là kết quả hỗ trợ. Hồ sơ chưa gắn hầm không bị tự nhập vào thống kê của hầm mới.

Báo cáo từng ảnh có thể in hoặc xuất JSON/CSV. JSON chứa tọa độ, nguồn định vị, phiên bản bản đồ và kết quả đối chiếu. Tóm tắt vệ sinh theo quy tắc `cleanliness-v2` (file `cleanliness.py`): CHƯA ĐẠT khi có chất bẩn, vết dầu, vùng ướt, gỉ vảy hoặc sơn bong rời; CẦN XÁC NHẬN khi chỉ có gỉ bề mặt hoặc hư hỏng lớp phủ; lỗi hoàn thiện sơn chỉ ghi nhận. % là hợp diện tích mặt nạ phân đoạn của các vùng cần xử lý chia diện tích ảnh (không cộng trùng). Khi ảnh đã định vị 4 mốc và mặt hầm có kích thước, báo cáo thêm diện tích m². Hồ sơ cũ lưu trước bản này vẫn hiển thị theo quy tắc `image-union-v1` (khung bao). Không có phát hiện không chứng minh hầm sạch.

## Kiểm thử

```bash
python3 CargoHold_AI_Project/code/test_dashboard.py
python3 CargoHold_AI_Project/code/test_hold3d.py
node tests/test_image_assessment.mjs
node tests/test_viewer_mapping.mjs
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python -m pytest tests/test_inspection_api.py tests/test_domain_api.py tests/test_dashboard_v2_static.py tests/test_dashboard_v2_races.py tests/test_viewer_browser.py
python tests/test_dashboard_v2_browser.py
```

API dùng mô hình YOLO giả và cơ sở dữ liệu tạm. Kiểm thử Chromium cần Playwright và Chromium (`python -m playwright install chromium`); kiểm tra trình duyệt/SQLite/API/3D không phải kiểm định độ chính xác YOLO hoặc sai số tọa độ ngoài thực địa. Các bài trình duyệt tên cũ `test_dashboard_browser.py` và `test_dashboard_api_browser.py` mô tả giao diện trước đợt thiết kế lại, không phải bộ nghiệm thu của giao diện V2.

Lịch sử chưa phân trang hoặc tự xóa; cần quản lý dung lượng, sao lưu dữ liệu và giới hạn tổng request ở reverse proxy. Không sửa trực tiếp cơ sở dữ liệu đang hoạt động.

## Mã nguồn

- [Giao diện kiểm tra](<dashboard/index.html>), [CSS](<dashboard/app.css>), [logic giao diện](<dashboard/app.js>).
- [Mô hình và tương tác 3D](<hold3d/viewer.js>).
- [Máy chủ](<../../server.py>), [lưu trữ xác thực](<../../auth_store.py>).
- Bản HTML cũ vẫn giữ tại [giao diện tham khảo](<../../index.html>); `/` phục vụ công cụ mới.
