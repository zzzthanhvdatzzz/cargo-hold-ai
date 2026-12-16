# Hướng dẫn đóng góp code (Fork & Pull Request)

Kho mã nguồn áp dụng quy trình **chỉ chủ dự án (`@zzzthanhvdatzzz`) được duyệt và merge vào `main`**. Thành viên không đẩy code trực tiếp lên nhánh `main` của kho chính.

## Các bước gửi thay đổi

1. Mở trang kho chính trên GitHub và bấm **Fork** (tạo bản sao về tài khoản GitHub cá nhân của bạn).
2. Clone bản fork về máy:
   ```bash
   git clone https://github.com/<tai-khoan-cua-ban>/cargo-hold-ai.git
   cd cargo-hold-ai
   git remote add upstream <URL-kho-chinh>
   ```
3. Trước khi làm việc mới, đồng bộ với kho chính và tạo nhánh riêng:
   ```bash
   git fetch upstream
   git checkout -b ten-tinh-nang upstream/main
   ```
4. Sửa code, chạy kiểm thử rồi commit và đẩy lên bản fork của bạn:
   ```bash
   git add -A
   git commit -m "Mô tả ngắn gọn thay đổi"
   git push -u origin ten-tinh-nang
   ```
5. Vào GitHub bấm **Compare & pull request** để gửi Pull Request về nhánh `main` của kho chính. `@zzzthanhvdatzzz` sẽ xem và duyệt merge.
