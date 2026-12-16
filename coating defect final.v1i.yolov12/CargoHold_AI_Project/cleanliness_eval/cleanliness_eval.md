# Đánh giá mức ảnh theo bài toán vệ sinh hầm hàng

- Thời điểm: 2026-12-16T01:45:38.752342+00:00
- Mô hình: `/Users/apple/Documents/Computer Vision/NCKH/coating defect final.v1i.yolov12/CargoHold_AI_Project/best.pt`
- Dữ liệu: `/Users/apple/Documents/Computer Vision/NCKH/coating defect final.v1i.yolov12/data.yaml` (tập `test`, 149 ảnh)
- Mục tiêu recall khi chọn ngưỡng: 0.8; bỏ qua vùng < 0.02% ảnh.

## mAP (Ultralytics)

```
{
  "skipped": "Tên lớp của dữ liệu khác mô hình; chỉ đánh giá mức ảnh theo nhóm vệ sinh."
}
```

## Ngưỡng đề xuất theo nhóm

| Nhóm | Số ảnh có nhãn | Ngưỡng | Precision | Recall | F1 | Specificity | Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---|
| Chất bẩn, cặn hàng, vết dầu | 10 | 0.05 | — | 0.000 | — | 1.000 | không ngưỡng nào đạt recall 0.8; chọn F1 cao nhất |
| Ẩm ướt, đọng nước | 0 | — | — | — | — | — | không có ảnh chứa nhóm này trong tập đánh giá |
| Gỉ vảy, sơn bong rời | 15 | 0.15 | 0.333 | 0.533 | 0.410 | 0.881 | không ngưỡng nào đạt recall 0.8; chọn F1 cao nhất |
| Gỉ bề mặt | 36 | 0.1 | 0.451 | 0.889 | 0.598 | 0.655 | ngưỡng cao nhất còn đạt recall ≥ 0.8 |
| Hư hỏng lớp phủ khác | 71 | 0.05 | 0.714 | 0.493 | 0.583 | 0.821 | không ngưỡng nào đạt recall 0.8; chọn F1 cao nhất |
| Kết luận CHƯA ĐẠT (gộp các nhóm chặn) | 25 | 0.15 | 0.346 | 0.360 | 0.353 | 0.863 | không ngưỡng nào đạt recall 0.8; chọn F1 cao nhất |

## Quét ngưỡng (recall / precision)

| Nhóm | 0.05 | 0.1 | 0.15 | 0.2 | 0.25 | 0.3 | 0.35 | 0.4 | 0.5 | 0.6 | 0.7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chất bẩn, cặn hàng, vết dầu | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — | 0.000 / — |
| Ẩm ướt, đọng nước | — / 0.000 | — / 0.000 | — / 0.000 | — / 0.000 | — / 0.000 | — / 0.000 | — / 0.000 | — / 0.000 | — / 0.000 | — / 0.000 | — / — |
| Gỉ vảy, sơn bong rời | 0.600 / 0.231 | 0.533 / 0.258 | 0.533 / 0.333 | 0.400 / 0.333 | 0.333 / 0.333 | 0.200 / 0.273 | 0.133 / 0.286 | 0.133 / 0.400 | 0.133 / 1.000 | 0.000 / — | 0.000 / — |
| Gỉ bề mặt | 0.917 / 0.384 | 0.889 / 0.451 | 0.778 / 0.483 | 0.667 / 0.490 | 0.556 / 0.444 | 0.500 / 0.514 | 0.444 / 0.571 | 0.444 / 0.615 | 0.250 / 0.643 | 0.167 / 0.667 | 0.111 / 1.000 |
| Hư hỏng lớp phủ khác | 0.493 / 0.714 | 0.338 / 0.706 | 0.254 / 0.720 | 0.197 / 0.700 | 0.155 / 0.688 | 0.141 / 0.769 | 0.127 / 0.750 | 0.085 / 0.667 | 0.042 / 0.500 | 0.000 / 0.000 | 0.000 / 0.000 |
| Kết luận CHƯA ĐẠT (gộp các nhóm chặn) | 0.400 / 0.244 | 0.360 / 0.273 | 0.360 / 0.346 | 0.240 / 0.316 | 0.200 / 0.312 | 0.120 / 0.250 | 0.080 / 0.250 | 0.080 / 0.333 | 0.080 / 0.667 | 0.000 / 0.000 | 0.000 / — |

Recall mức ảnh: trong các ảnh có nhóm lỗi theo nhãn, tỷ lệ ảnh hệ thống báo đúng nhóm đó. Specificity: trong các ảnh không có nhóm đó, tỷ lệ ảnh hệ thống không báo nhầm.
