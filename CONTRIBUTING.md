# Hướng dẫn đóng góp code (Pull Request)

Nhánh `main` đã được bảo vệ: thành viên không đẩy code hoặc chỉnh sửa trực tiếp lên `main`. Mọi thay đổi phải gửi qua **Pull Request** và cần **Code Owner (`@zzzthanhvdatzzz`)** duyệt trước khi merge.

## Quy trình cho thành viên trong nhóm (`write`)

1. Lấy bản mới nhất từ `main` và tạo nhánh riêng:
   ```bash
   git fetch origin
   git checkout -b ten-tinh-nang origin/main
   ```
2. Sửa code, chạy kiểm thử, commit và đẩy lên nhánh riêng của bạn:
   ```bash
   git add -A
   git commit -m "Mô tả ngắn gọn thay đổi"
   git push -u origin ten-tinh-nang
   ```
3. Mở GitHub bấm **Compare & pull request** vào nhánh `main`. Chờ `@zzzthanhvdatzzz` xem xét và duyệt merge.

*(Nếu đẩy thêm commit mới sau khi đã duyệt, phê duyệt cũ sẽ tự động hủy để duyệt lại. Nếu bạn là người ngoài không có quyền `write`, hãy Fork kho về tài khoản cá nhân rồi gửi Pull Request.)*
