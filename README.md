# CargoHold AI

Ứng dụng kiểm tra hầm hàng bằng ảnh và mô hình YOLO, với bảng điều khiển kiểm tra và trình xem mô hình tàu 3D.

## Chạy trên máy

```bash
cd "coating defect final.v1i.yolov12"
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install fastapi 'uvicorn[standard]' python-multipart pillow ultralytics
python auth_store.py --init-admin
python server.py --port 8001 --model "CargoHold_AI_Project/best.pt"
```

Mở [bảng điều khiển](http://localhost:8001) và đăng nhập bằng tài khoản `admin`. Lệnh khởi tạo lưu mật khẩu trong `.cargo_private/ADMIN_LOGIN.txt`.

- [Hướng dẫn bảng điều khiển](<coating defect final.v1i.yolov12/CargoHold_AI_Project/code/README_DASHBOARD.md>)
- [Hướng dẫn mô hình hầm tàu 3D](<coating defect final.v1i.yolov12/CargoHold_AI_Project/code/README_HAM_TAU_3D.md>)
- [Tài liệu API kiểm tra](<coating defect final.v1i.yolov12/docs/API_INSPECTION_V2.md>)
