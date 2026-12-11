# Báo cáo đánh giá mô hình lai hai tầng

> Bản tiếng Việt của [báo cáo gốc](<hybrid_validation_report.md>). Giữ nguyên số liệu, mã kiểm tra và định danh lớp để tiện đối chiếu. Phần giải thích thêm nằm trong [hướng dẫn đọc kết quả](<../HUONG_DAN_KET_QUA_VI.md>).

- Thời điểm tạo báo cáo gốc: `2026-11-07T15:55:19+07:00`
- Trọng số mô hình: [best.pt](<../best.pt>) (đường dẫn ghi trong báo cáo gốc: `CargoHold_AI_Project\best.pt`).
- Dữ liệu: `extra_datasets\_merged_cargo_hold_fine\cargo_hold_unified_seg.yaml`
- Kết quả kiểm tra các ngưỡng yêu cầu: **KHÔNG ĐẠT (FAIL)**.

## Tầng 1 — kiểm tra dữ liệu

- Kiểm tra dữ liệu đạt yêu cầu: **Có (True)**.
- Số ảnh: 24421
- Số đối tượng được gán nhãn: 114642
- Các vấn đề được ghi nhận: {} (không có).

## Tầng 2 — chỉ số phân đoạn theo từng loại lỗi chi tiết (Ultralytics)

- mAP50-95 của mặt nạ phân đoạn: **0.2234**
- mAP50 của mặt nạ phân đoạn: 0.4481
- mAP75 của mặt nạ phân đoạn: 0.1858
- mAP50-95 của khung bao: 0.2676
- Các lớp có nhãn chuẩn (GT): gỉ bề mặt (`surface_rust`), bong tróc sơn dạng mảng (`paint_peeling`), bong vảy sơn (`paint_flaking`), phồng rộp sơn (`paint_blistering`), nứt sơn (`paint_crack`), chảy xệ sơn (`paint_sagging`), sần da cam (`paint_orange_peel`), trầy xước sơn (`paint_scratches`), hư hại lớp sơn (`paint_damage`), vùng ướt/đọng nước (`wet_area_water`), vết nước (`water_marks`), vết dầu (`oil_marks`), lỗ kim trên màng sơn (`paint_pinholes`), lỗ do dung môi thoát ra (`paint_solvent_pop`), hạt bụi nổi trên màng sơn (`paint_dust_nibs`), khuyết tật mắt cá (`paint_fisheye`).
- Các lớp không có nhãn chuẩn: không có.
- mAP50-95 của mặt nạ theo toàn bộ tập lớp quy định (lớp vắng mặt được tính là 0): 0.2234

| Loại lỗi | Định danh gốc | mAP50-95 của mặt nạ |
|---|---|---:|
| Gỉ bề mặt | surface_rust | 0.1439 |
| Bong tróc sơn dạng mảng | paint_peeling | 0.2442 |
| Bong vảy sơn | paint_flaking | 0.1349 |
| Phồng rộp sơn | paint_blistering | 0.1643 |
| Nứt sơn | paint_crack | 0.1272 |
| Chảy xệ sơn | paint_sagging | 0.1341 |
| Sần da cam | paint_orange_peel | 0.3692 |
| Trầy xước sơn | paint_scratches | 0.1355 |
| Hư hại lớp sơn | paint_damage | 0.4168 |
| Vùng ướt/đọng nước | wet_area_water | 0.5216 |
| Vết nước | water_marks | 0.2823 |
| Vết dầu | oil_marks | 0.0740 |
| Lỗ kim trên màng sơn | paint_pinholes | 0.2454 |
| Lỗ do dung môi thoát ra | paint_solvent_pop | 0.1212 |
| Hạt bụi nổi trên màng sơn | paint_dust_nibs | 0.1348 |
| Khuyết tật mắt cá | paint_fisheye | 0.3243 |

## Tầng 1 — chỉ số theo nhóm lỗi ở cấp đối tượng, tại IoU 0.5

- Số ảnh: đã xử lý 2326 ảnh, chọn 2326/2326 ảnh (cách lấy mẫu: toàn bộ; hạt giống ngẫu nhiên: 42).
- Số đối tượng theo nhãn chuẩn / số đối tượng dự đoán: 11125 / 6762
- F1 trung bình đều giữa các nhóm (Macro-F1): **0.4570**
- Các chỉ số gộp toàn bộ đối tượng (micro): độ chính xác dự đoán (precision) = 0.557232; độ bao phủ (recall) = 0.338697; F1 = 0.421312.
- Số đối tượng ghép khớp: 3769
- Tỷ lệ phân loại đúng nhóm lỗi trên các đối tượng ghép khớp: 0.9997
- Tỷ lệ phân loại đúng loại lỗi chi tiết trên các đối tượng ghép khớp: 0.9928
- Tỷ lệ nhầm sang nhóm lỗi khác: **0.0003**
- Các tỷ lệ phân loại đúng và tỷ lệ nhầm nhóm chỉ tính trên đối tượng ghép khớp. Đối tượng có nhãn chuẩn nhưng không ghép được với dự đoán được tính là bỏ sót (FN), không phải lỗi phân loại nhóm.

| Nhóm lỗi | Định danh gốc | Số đối tượng chuẩn | TP — đúng | FP — báo nhầm | FN — bỏ sót | Độ chính xác dự đoán | Độ bao phủ | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Nhiễm bẩn | contamination | 193 | 37 | 29 | 156 | 0.5606 | 0.1917 | 0.2857 |
| Suy giảm bề mặt | surface_degradation | 10386 | 3376 | 2819 | 7010 | 0.5450 | 0.3251 | 0.4072 |
| Ẩm ướt | moisture | 546 | 355 | 146 | 191 | 0.7086 | 0.6502 | 0.6781 |

## Các tiêu chí không đạt

> Giá trị ở bảng dưới giữ nguyên độ chính xác của báo cáo gốc; vì vậy có nhiều chữ số hơn các bảng tổng hợp bên trên.

| Mã kiểm tra | Nội dung | Giá trị | Ngưỡng yêu cầu |
|---|---|---|---|
| gate.tier2_seg_map_low | mAP50-95 phân đoạn ở tầng 2 thấp hơn ngưỡng. | 0.22335300360591342 | 0.3 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp gỉ bề mặt thấp hơn ngưỡng. | 0.14392687931523876 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp bong vảy sơn thấp hơn ngưỡng. | 0.13487280657973927 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp phồng rộp sơn thấp hơn ngưỡng. | 0.16430688715122824 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp nứt sơn thấp hơn ngưỡng. | 0.1271616017409408 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp chảy xệ sơn thấp hơn ngưỡng. | 0.13413276901667587 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp trầy xước sơn thấp hơn ngưỡng. | 0.13546280606691294 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp vết dầu thấp hơn ngưỡng. | 0.07398333342081195 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp lỗ do dung môi thoát ra thấp hơn ngưỡng. | 0.12123850102578611 | 0.2 |
| gate.tier2_per_class_map_low | mAP50-95 phân đoạn của lớp hạt bụi nổi trên màng sơn thấp hơn ngưỡng. | 0.13482735611487157 | 0.2 |
| gate.tier1_macro_f1_low | Macro-F1 theo nhóm lỗi ở tầng 1 thấp hơn ngưỡng. | 0.457018 | 0.6 |
| gate.tier1_recall_low | Độ bao phủ của nhóm nhiễm bẩn ở tầng 1 thấp hơn ngưỡng. | 0.19171 | 0.7 |
| gate.tier1_recall_low | Độ bao phủ của nhóm suy giảm bề mặt ở tầng 1 thấp hơn ngưỡng. | 0.325053 | 0.65 |

## Cảnh báo

Không có cảnh báo.

> Không có cảnh báo không đồng nghĩa với đạt yêu cầu: kết quả kiểm tra các ngưỡng ở trên vẫn là **KHÔNG ĐẠT**.

## Diễn giải nhanh — bổ sung cho người đọc

- Dữ liệu vượt qua bước kiểm tra, nhưng chất lượng dự đoán chưa đạt các ngưỡng đã đặt ra.
- mAP50-95 phân đoạn là 0.2234, thấp hơn ngưỡng 0.3. Đây không phải tỷ lệ phần trăm ảnh được nhận diện đúng.
- Độ bao phủ gộp là 0.338697: tại thiết lập đánh giá này, mô hình còn bỏ sót nhiều đối tượng có nhãn chuẩn.
- Tỷ lệ phân loại đúng nhóm 0.9997 chỉ áp dụng cho những đối tượng đã ghép khớp, không đại diện cho khả năng phát hiện tất cả lỗi.
- Trong bảng lớp chi tiết, vùng ướt/đọng nước có mAP50-95 cao nhất (0.5216), còn vết dầu thấp nhất (0.0740).
- Đây là bản dịch và diễn giải kết quả đã có, không phải một lần huấn luyện hoặc đánh giá lại mô hình.
