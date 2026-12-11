# Hướng dẫn đọc kết quả CargoHold AI bằng tiếng Việt

## 1. Đọc tài liệu nào trước?

1. [Báo cáo đánh giá đầy đủ — tiếng Việt](<hybrid_validation_full/hybrid_validation_report_vi.md>): kết quả đánh giá đầy đủ ngày 2026-11-07, nên đọc trước.
2. [Báo cáo cũ trên 200 ảnh — tiếng Việt](<hybrid_validation/LEGACY_200_PREFIX_vi.md>): chỉ để so sánh lịch sử, không phải kết quả kiểm tra ngưỡng hiện tại.
3. [Bảng kết quả huấn luyện gốc](<runs/yolo11m_seg_cargo_hold/results.csv>): số liệu theo từng vòng huấn luyện; xem cách đọc cột ở mục 4.

Các bản gốc, mã nguồn, trọng số và dữ liệu số được giữ nguyên. Các tên kỹ thuật tiếng Anh được giữ bên cạnh bản dịch khi cần để đối chiếu. Tài liệu hướng dẫn này là phần giải thích bổ sung, không phải báo cáo được sinh từ một lần chạy mới.

## 2. Các thuật ngữ và chỉ số

| Thuật ngữ | Nghĩa tiếng Việt và cách hiểu |
|---|---|
| Validation / valid / val | Xác thực: đánh giá trên tập dữ liệu dùng để theo dõi chất lượng mô hình; không mặc nhiên đồng nghĩa với tập kiểm thử độc lập. |
| Tier | Tầng đánh giá. Báo cáo phân biệt nhóm lỗi tổng quát ở tầng 1 và loại lỗi chi tiết ở tầng 2. |
| Class / fine class | Lớp / loại lỗi chi tiết. |
| Family | Nhóm lỗi tổng quát. |
| Ground truth / GT | Nhãn chuẩn dùng làm mốc so sánh với dự đoán. |
| Instance | Một đối tượng riêng lẻ; một ảnh có thể có nhiều đối tượng. |
| Mask | Mặt nạ phân đoạn: vùng điểm ảnh của một đối tượng. |
| Box / bounding box | Khung chữ nhật bao quanh đối tượng. |
| IoU | Mức chồng khớp giữa vùng dự đoán và vùng chuẩn: diện tích giao chia cho diện tích hợp. |
| TP | Dự đoán đúng, ghép được với đối tượng chuẩn theo tiêu chí đánh giá. |
| FP | Dự đoán báo nhầm, không được tính là một ghép khớp đúng. |
| FN | Đối tượng chuẩn bị bỏ sót. |
| Support | Số đối tượng chuẩn của một nhóm/lớp. |
| Precision | Độ chính xác dự đoán = TP / (TP + FP). Trong các đối tượng mô hình báo có lỗi, bao nhiêu là đúng? |
| Recall | Độ bao phủ = TP / (TP + FN). Trong các đối tượng lỗi thực sự có, mô hình tìm được bao nhiêu? |
| F1 | Trung bình điều hòa của precision và recall: 2 × precision × recall / (precision + recall). |
| Macro-F1 | Trung bình F1 của các nhóm theo quy ước của bộ đánh giá; tránh để nhóm đông đối tượng hoàn toàn lấn át nhóm ít đối tượng. |
| Micro | Gộp TP, FP, FN của các nhóm trước khi tính chỉ số. |
| AP | Diện tích dưới đường cong precision–recall theo quy trình đánh giá. |
| mAP50 | AP trung bình giữa các lớp, tại ngưỡng IoU 0.50. |
| mAP75 | AP trung bình giữa các lớp, tại ngưỡng IoU 0.75. |
| mAP50-95 | AP trung bình qua các lớp và các ngưỡng IoU từ 0.50 đến 0.95, bước 0.05; yêu cầu định vị chặt chẽ hơn mAP50. |
| Matched instances | Các đối tượng đã ghép khớp giữa dự đoán và nhãn chuẩn. |
| Family accuracy | Tỷ lệ phân loại đúng nhóm lỗi; trong báo cáo này chỉ tính trên các đối tượng ghép khớp. |
| Fine accuracy | Tỷ lệ phân loại đúng loại lỗi chi tiết; trong báo cáo này chỉ tính trên các đối tượng ghép khớp. |
| Cross-family rate | Tỷ lệ nhầm sang nhóm lỗi khác, chỉ tính trên các đối tượng ghép khớp trong báo cáo này. |
| Gate | Bộ kiểm tra các ngưỡng chất lượng đã cấu hình. PASS = đạt; FAIL = không đạt. |
| Warning | Cảnh báo; khác với tiêu chí không đạt. Không có cảnh báo không có nghĩa là đạt mọi ngưỡng. |
| Seed | Hạt giống ngẫu nhiên, giúp tái lập các thao tác có dùng tính ngẫu nhiên. |

**Lưu ý:** mAP 0.2234 có thể biểu diễn trên thang phần trăm là 22.34%, nhưng **không có nghĩa mô hình nhận diện đúng 22.34% số ảnh**. Tương tự, tỷ lệ phân loại đúng nhóm rất cao trên đối tượng ghép khớp không có nghĩa mô hình phát hiện được hầu hết đối tượng.

## 3. Bảng tên loại lỗi

Tên dịch nhằm giúp đọc hiểu; không thay thế định danh lớp trong dữ liệu hoặc mô hình. Những từ gần nghĩa như “peeling” và “flaking” vẫn được tách riêng để giữ nguyên hệ lớp gốc.

| Định danh | Tên tiếng Việt |
|---|---|
| surface_rust | Gỉ bề mặt |
| paint_peeling | Bong tróc sơn dạng mảng |
| paint_flaking | Bong vảy sơn |
| paint_blistering | Phồng rộp sơn |
| paint_crack | Nứt sơn |
| paint_sagging | Chảy xệ sơn |
| paint_orange_peel | Sần da cam |
| paint_scratches | Trầy xước sơn |
| paint_damage | Hư hại lớp sơn |
| wet_area_water | Vùng ướt/đọng nước |
| water_marks | Vết nước |
| oil_marks | Vết dầu |
| paint_pinholes | Lỗ kim trên màng sơn |
| paint_solvent_pop | Lỗ do dung môi thoát ra |
| paint_dust_nibs | Hạt bụi nổi trên màng sơn |
| paint_fisheye | Khuyết tật mắt cá |
| contamination | Nhóm nhiễm bẩn |
| surface_degradation | Nhóm suy giảm bề mặt |
| moisture | Nhóm ẩm ướt |

## 4. Cách đọc bảng kết quả huấn luyện

Nguồn: [bảng kết quả gốc](<runs/yolo11m_seg_cargo_hold/results.csv>). Giữ nguyên tên cột để các công cụ xử lý kết quả vẫn hoạt động.

| Cột hoặc nhóm cột | Nghĩa tiếng Việt |
|---|---|
| epoch | Vòng huấn luyện. |
| time | Thời gian được nhật ký ghi lại, đơn vị giây; không tự cộng hoặc xem là tổng thời gian toàn bộ dự án. Trong dữ liệu này giá trị có giảm giữa một số vòng. |
| train/box_loss | Hàm mất mát định vị khung bao trên tập huấn luyện. |
| train/seg_loss | Hàm mất mát phân đoạn trên tập huấn luyện. |
| train/cls_loss | Hàm mất mát phân loại trên tập huấn luyện. |
| train/dfl_loss | Hàm mất mát DFL (Distribution Focal Loss), hỗ trợ học định vị khung bao. |
| train/sem_loss | Hàm mất mát phân đoạn ngữ nghĩa được nhật ký ghi lại; giá trị 0 không tự nó chứng minh chất lượng hoàn hảo. |
| metrics/precision(B) | Độ chính xác dự đoán của khung bao. |
| metrics/recall(B) | Độ bao phủ của khung bao. |
| metrics/mAP50(B) | mAP khung bao tại IoU 0.50. |
| metrics/mAP50-95(B) | mAP khung bao qua các ngưỡng IoU 0.50–0.95. |
| metrics/precision(M) | Độ chính xác dự đoán của mặt nạ. |
| metrics/recall(M) | Độ bao phủ của mặt nạ. |
| metrics/mAP50(M) | mAP mặt nạ tại IoU 0.50. |
| metrics/mAP50-95(M) | mAP mặt nạ qua các ngưỡng IoU 0.50–0.95. |
| val/box_loss | Hàm mất mát định vị khung bao trên tập xác thực. |
| val/seg_loss | Hàm mất mát phân đoạn trên tập xác thực. |
| val/cls_loss | Hàm mất mát phân loại trên tập xác thực. |
| val/dfl_loss | Hàm mất mát DFL trên tập xác thực. |
| val/sem_loss | Hàm mất mát phân đoạn ngữ nghĩa trên tập xác thực được nhật ký ghi lại. |
| lr/pg0, lr/pg1, lr/pg2 | Tốc độ học của ba nhóm tham số bộ tối ưu. |

Nhìn chung, hàm mất mát càng thấp càng tốt trong cùng một cấu hình so sánh; precision, recall, F1 và mAP càng cao càng tốt. Không nên so sánh trực tiếp các loại hàm mất mát khác nhau chỉ qua độ lớn của chúng.

### Một vài mốc trong nhật ký hiện có

- Nhật ký có 100 vòng huấn luyện, từ vòng 1 đến vòng 100.
- mAP50-95 mặt nạ ở vòng 1: 0.02402; vòng 100: 0.22638.
- mAP50-95 mặt nạ cao nhất trong bảng: 0.22852 tại vòng 62.
- mAP50-95 khung bao ở vòng 100: 0.26961.

**Không nhầm hai nguồn:** các con số theo vòng huấn luyện ở trên là từ nhật ký huấn luyện; mAP50-95 mặt nạ 0.2234 trong báo cáo đầy đủ là từ lần đánh giá riêng đã lưu. Không thay thế số liệu của nguồn này bằng số liệu của nguồn kia, và không suy ra tệp trọng số tốt nhất chỉ từ một cột trong nhật ký.

## 5. Tóm tắt kết quả đầy đủ

- Kiểm tra dữ liệu: đạt.
- Kiểm tra các ngưỡng chất lượng mô hình: không đạt.
- Tầng 2: mAP50-95 mặt nạ 0.2234, dưới ngưỡng 0.3.
- Tầng 1: Macro-F1 0.4570, dưới ngưỡng 0.6.
- Độ bao phủ nhóm nhiễm bẩn: 0.19171, dưới ngưỡng 0.7.
- Độ bao phủ nhóm suy giảm bề mặt: 0.325053, dưới ngưỡng 0.65.

Các nhận xét này diễn giải báo cáo đã lưu, không xác nhận khả năng triển khai thực tế hoặc độ tổng quát trên một tập dữ liệu độc lập.
