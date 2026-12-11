# Báo cáo cũ của tầng 1 trên 200 ảnh (2026-11-06)

> **Bản tóm tắt được lưu lại — chỉ dùng để tham khảo lịch sử.** Các tệp JSON/Markdown được tạo ban đầu đã bị ghi đè trong lần chạy lại trên toàn bộ tập xác thực ngày 2026-11-07. Tài liệu này giữ lại các số liệu chính đã ghi nhận để có thể so sánh với lần chạy có thiên lệch lấy mẫu. **Không dùng tài liệu này làm kết quả kiểm tra ngưỡng hiện tại.**
>
> Bản dịch của [báo cáo cũ gốc](<LEGACY_200_PREFIX.md>).

- Mẫu đánh giá tầng 1: **200** ảnh đầu tiên của tập xác thực, sắp xếp theo tên tệp. Đây là cách lấy mẫu có thiên lệch: không có lớp vùng ướt/đọng nước (`wet_area_water`), chỉ có 9 đối tượng vết dầu (`oil_marks`).
- F1 trung bình đều giữa các nhóm (Macro-F1) ở tầng 1: **0.7322**
- Số đối tượng ghép khớp: **583**
- Tỷ lệ phân loại đúng nhóm lỗi trên các đối tượng ghép khớp: 1.0000
- Tỷ lệ nhầm sang nhóm lỗi khác: 0.0000
- Tầng 2 (đã đánh giá trên toàn bộ tập xác thực): mAP50-95 của mặt nạ **0.2233**, mAP50 của mặt nạ 0.4481, mAP75 của mặt nạ 0.1857, mAP50-95 của khung bao 0.2675.
- Kết quả kiểm tra ngưỡng: **KHÔNG ĐẠT (FAIL)**, có 11 tiêu chí không đạt.
- Cảnh báo: `gate.tier1_family_not_in_valid` — nhóm ẩm ướt không có nhãn chuẩn trong 200 ảnh đầu tiên.

| Nhóm lỗi | Định danh gốc | TP — đúng | FP — báo nhầm | FN — bỏ sót | Độ chính xác dự đoán | Độ bao phủ | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Nhiễm bẩn | contamination | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 |
| Suy giảm bề mặt | surface_degradation | 580 | 474 | 864 | 0.5503 | 0.4017 | 0.4644 |
| Ẩm ướt | moisture | 0 | 0 | 0 | 0.0000 | 0.0000 | 0.0000 |

## Báo cáo đầy đủ thay thế

Xem [báo cáo tiếng Việt trên toàn bộ tập xác thực](<../hybrid_validation_full/hybrid_validation_report_vi.md>) hoặc [báo cáo gốc trên toàn bộ tập xác thực](<../hybrid_validation_full/hybrid_validation_report.md>).

**Giải thích bổ sung:** Macro-F1 0.7322 của lần chạy cũ không nên được dùng để khẳng định mô hình tốt hơn kết quả 0.4570 của lần chạy đầy đủ: hai lần đánh giá dùng phạm vi ảnh khác nhau, và mẫu 200 ảnh đầu thiếu tính đại diện. Các giá trị 0 ở nhóm ẩm ướt trong bảng cũ không chứng minh khả năng nhận diện nhóm này, vì mẫu không có đối tượng chuẩn thuộc nhóm đó.
