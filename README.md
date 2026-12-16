# CargoHold AI: hệ thống hỗ trợ kiểm tra vệ sinh hầm hàng

Ứng dụng nhận ảnh chụp các mặt hầm hàng tàu rời, dùng mô hình YOLO11m-seg tìm chất bẩn, vết dầu, vùng ướt, gỉ và sơn bong, rồi đưa ra đánh giá sơ bộ theo mức **grain clean**. Kết quả được gắn vào tàu, hầm, mặt hầm và hiển thị trên mô hình tàu 3D. Người kiểm tra là người kết luận cuối cùng; hệ thống không cấp chứng nhận vệ sinh.

## Chạy trên máy

Mã ứng dụng nằm trong thư mục `coating defect final.v1i.yolov12`.

```bash
cd "coating defect final.v1i.yolov12"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python auth_store.py --init-admin          # mật khẩu admin lưu ở .cargo_private/ADMIN_LOGIN.txt
python server.py                            # mặc định http://localhost:8001, mô hình lấy từ models.json
```

Đăng nhập bằng `admin`, rồi đổi mật khẩu trong giao diện. File `ADMIN_LOGIN.txt` tự xóa sau lần đổi mật khẩu đầu tiên.

Tùy chọn của `server.py`:

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--host` | `127.0.0.1` | Chỉ mở trên máy này. Dùng `0.0.0.0` khi demo trong LAN; nên đặt sau proxy HTTPS vì server chạy HTTP |
| `--port` | `8001` | Cổng |
| `--model` | mục `default` trong `models.json` | Đường dẫn trọng số. Trọng số không thuộc bài toán (ví dụ mô hình COCO) bị từ chối |
| `--imgsz` | theo trọng số (640) | Kích thước ảnh khi suy luận |
| `--tiling` | `auto` | Chia ô ảnh lớn để giữ lỗi nhỏ; `auto` chỉ chia khi cạnh dài > 3 × imgsz |

Tạo thêm tài khoản cho người kiểm tra (mật khẩu ghi vào `.cargo_private/LOGIN_<tên>.txt`, không in ra màn hình):

```bash
python auth_store.py --add-user nguyenvana --role inspector
```

Chỉ tài khoản `admin` được đổi mô hình dùng chung. Danh sách mô hình được phép nằm trong [models.json](<coating defect final.v1i.yolov12/models.json>).

## Cách hệ thống đánh giá

Quy tắc nằm trong [cleanliness.py](<coating defect final.v1i.yolov12/cleanliness.py>):

- **CHƯA ĐẠT** khi ảnh có chất bẩn hoặc vết dầu, vùng ướt, gỉ vảy hoặc sơn bong rời.
- **CẦN XÁC NHẬN** khi chỉ có gỉ bề mặt hoặc hư hỏng lớp phủ khác.
- **Chưa thấy yếu tố không đạt** khi AI không thấy vùng nào ảnh hưởng vệ sinh. Kết quả này không chứng minh hầm sạch.
- Lỗi hoàn thiện sơn (sần da cam, hạt bụi, mắt cá...) chỉ được ghi nhận.

Diện tích tính theo mặt nạ phân đoạn. Khi ảnh được định vị bằng 4 mốc (thủ công, mốc cố định hoặc 4 thẻ ArUco) và mặt hầm đã khai báo kích thước, hệ thống quy đổi ra m². Cấp gỉ theo ISO 4628-3 và tình trạng lớp phủ GOOD/FAIR/POOR theo cách gọi của IACS là ước lượng từ ảnh.

## Đánh giá mô hình

```bash
python CargoHold_AI_Project/code/evaluate_cleanliness.py --data <data.yaml> --split test
```

Script báo cáo recall, precision, specificity mức ảnh cho từng nhóm vệ sinh và cho kết luận CHƯA ĐẠT, rồi đề xuất ngưỡng tin cậy. Kết quả chạy thử trên tập test Roboflow có sẵn nằm ở [cleanliness_eval](<coating defect final.v1i.yolov12/CargoHold_AI_Project/cleanliness_eval/cleanliness_eval.md>).

Yêu cầu dữ liệu cho bài toán vệ sinh hầm (lớp cần bổ sung, cách chụp, cách chia tập): [DATASET_VE_SINH_HAM.md](<coating defect final.v1i.yolov12/docs/DATASET_VE_SINH_HAM.md>).

## Kiểm thử

```bash
python -m pip install -r requirements-dev.txt
python -m playwright install chromium
python -m pytest tests
node tests/test_image_assessment.mjs && node tests/test_viewer_mapping.mjs
```

## Tài liệu khác

- [Hướng dẫn bảng điều khiển](<coating defect final.v1i.yolov12/CargoHold_AI_Project/code/README_DASHBOARD.md>)
- [Hướng dẫn mô hình hầm tàu 3D](<coating defect final.v1i.yolov12/CargoHold_AI_Project/code/README_HAM_TAU_3D.md>)
- [Tài liệu API kiểm tra](<coating defect final.v1i.yolov12/docs/API_INSPECTION_V2.md>)
- [Cách đọc kết quả huấn luyện](<coating defect final.v1i.yolov12/CargoHold_AI_Project/HUONG_DAN_KET_QUA_VI.md>)

## Dữ liệu và trọng số không nằm trong git

Bộ dữ liệu gộp 24.421 ảnh dùng để huấn luyện `best.pt` (`_merged_cargo_hold_fine`) không có trong repo. Thư mục `train/`, `valid/`, `test/` cạnh `data.yaml` là bộ Roboflow 18 lớp khác (lỗi sơn cầu), chỉ dùng để chạy thử. Các file lớn sau nằm ngoài git và có thể chuyển sang ổ lưu trữ riêng: `CargoHold_AI_Project.rar` (4,3 GB), hai file zip dataset, thư mục `coating defect final.v1i.yolov12 2/`, các checkpoint `epochN.pt` trong `CargoHold_AI_Project/runs/yolo11m_seg_cargo_hold/weights/` (khoảng 4,5 GB).
