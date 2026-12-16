# Bộ dữ liệu cho bài toán hỗ trợ kiểm tra vệ sinh hầm hàng

Tài liệu này mô tả dữ liệu cần thu thập để mô hình khớp với đề tài "Hệ thống hỗ trợ kiểm tra vệ sinh hầm hàng". Mô hình hiện tại (`CargoHold_AI_Project/best.pt`, 16 lớp) học từ ảnh lỗi sơn công khai, nên chỉ một phần lớp liên quan trực tiếp tới vệ sinh hầm.

## 1. Tiêu chí vệ sinh dùng trong hệ thống

Hệ thống đối chiếu với mức **grain clean**, mức thường được yêu cầu trong hợp đồng thuê tàu khi chở ngũ cốc và hàng rời sạch. Hầm đạt grain clean khi đã quét, rửa nước ngọt, khô, không mùi, không còn cặn hàng cũ, không có gỉ vảy bong rời và sơn bong tróc rời. Gỉ bám chắc và lớp phủ xuống cấp nhưng không bong rời thường được ghi nhận, không tự động làm hầm không đạt.

Quy tắc trong [cleanliness.py](../cleanliness.py):

| Nhóm | Lớp hiện có trong mô hình | Ảnh hưởng tới kết luận |
|---|---|---|
| `contamination`: chất bẩn, cặn hàng, vết dầu | `oil_marks`, `water_marks` | CHƯA ĐẠT, cần vệ sinh lại |
| `moisture`: ẩm ướt, đọng nước | `wet_area_water` | CHƯA ĐẠT, cần làm khô |
| `loose_coating`: gỉ vảy, sơn bong rời | `paint_peeling`, `paint_flaking` | CHƯA ĐẠT, cần cạo bỏ |
| `rust`: gỉ bề mặt | `surface_rust` | CẦN XÁC NHẬN (người kiểm tra xem gỉ có bong rời không) |
| `coating_defect`: hư hỏng lớp phủ khác | `paint_blistering`, `paint_crack`, `paint_damage`, `paint_scratches` | CẦN XÁC NHẬN |
| `cosmetic`: lỗi hoàn thiện sơn | `paint_sagging`, `paint_orange_peel`, `paint_pinholes`, `paint_solvent_pop`, `paint_dust_nibs`, `paint_fisheye` | Chỉ ghi nhận |

Vùng nhỏ hơn 0,02% diện tích ảnh vẫn được liệt kê nhưng không dùng để kết luận. Các ngưỡng nằm ở đầu file `cleanliness.py` và có thể chỉnh sau khi có kết quả đánh giá trên ảnh hầm thật.

## 2. Lớp cần bổ sung khi gán nhãn dữ liệu mới

Mô hình hiện tại thiếu các loại bẩn phổ biến nhất khi giám định hầm. `cleanliness.py` đã khai báo sẵn các tên lớp dưới đây, nên chỉ cần huấn luyện lại với đúng tên là hệ thống nhận ra.

| Tên lớp | Nhóm | Mô tả để gán nhãn |
|---|---|---|
| `cargo_residue` | contamination | Cặn hàng cũ: ngũ cốc, than, quặng, phân bón, xi măng bám trên đáy, vách, gân, mép két hông |
| `dust_dirt` | contamination | Bụi, đất, bùn phủ thành lớp nhìn thấy được |
| `debris` | contamination | Rác, gỗ chèn, dây buộc, nilon, vật lạ |
| `loose_rust_scale` | loose_coating | Gỉ vảy đang bong, phồng lên khỏi bề mặt thép |
| `oil_marks` | contamination | Vết dầu, mỡ (giữ tên lớp hiện có) |
| `wet_area_water` | moisture | Vùng ướt, vũng nước (giữ tên lớp hiện có) |
| `paint_flaking`, `paint_peeling` | loose_coating | Sơn bong vảy, bong mảng (giữ tên lớp hiện có) |
| `surface_rust` | rust | Gỉ bám chắc (giữ tên lớp hiện có) |

Các lớp `paint_orange_peel`, `paint_dust_nibs`, `paint_fisheye`, `paint_solvent_pop`, `paint_pinholes`, `paint_sagging` là lỗi hoàn thiện sơn trong xưởng; khi gán nhãn ảnh hầm thật có thể bỏ, hoặc gộp vào một lớp `coating_cosmetic`.

Gán nhãn dạng polygon (segmentation) để hệ thống tính được diện tích theo m².

## 3. Thu thập ảnh

- Nguồn: tàu thực tập của trường, công ty giám định hàng hải, cảng, đội vệ sinh hầm. Xin phép chủ tàu trước khi chụp.
- Mỗi hầm chụp đủ 5 mặt (đáy, vách trước, vách sau, mạn trái, mạn phải), thêm các vùng khó: mép két hông (hopper), két đỉnh mạn (topside), gân vách, chân thang, nắp hầm.
- Chụp cả hầm trước và sau vệ sinh để có ảnh "sạch" làm mẫu âm. Thiếu ảnh sạch, mô hình sẽ báo nhầm nhiều.
- Ghi lại: tên tàu, số hầm, mặt hầm, hàng chuyến trước, thời điểm (trước/sau vệ sinh), kết luận của giám định viên (đạt/không đạt grain clean). Kết luận này là nhãn mức ảnh để đánh giá hệ thống.
- Nếu có thể, dán 4 thẻ ArUco DICT_4X4_50 (ID 0 đến 3) ở bốn góc vùng chụp để hệ thống tự định vị và tính m².

## 4. Chia tập và đánh giá

- Chia theo tàu hoặc theo hầm, không chia ngẫu nhiên theo ảnh, để ảnh cùng một hầm không nằm ở cả train và test.
- Giữ riêng một tập test chỉ gồm ảnh hầm thật, không dùng để chọn checkpoint.
- Đánh giá bằng script [evaluate_cleanliness.py](../CargoHold_AI_Project/code/evaluate_cleanliness.py): báo cáo recall, precision, specificity mức ảnh cho từng nhóm và cho kết luận CHƯA ĐẠT, đồng thời đề xuất ngưỡng tin cậy theo mục tiêu recall (mặc định 0,8).
- So sánh kết luận của hệ thống với kết luận của giám định viên trên cùng ảnh (bảng nhầm lẫn đạt/không đạt). Đây là con số nên đưa vào báo cáo NCKH, cạnh mAP.

## 5. Giới hạn cần nêu trong báo cáo

- Kết luận chỉ dựa trên ảnh. Mùi, cặn trong khe kín, độ khô thực tế và tình trạng nắp hầm cần người kiểm tra.
- Tỷ lệ diện tích tính trên ảnh phụ thuộc góc chụp. Diện tích m² chỉ có khi ảnh được định vị bằng 4 mốc và mặt hầm đã khai báo kích thước; phép chiếu giả định mặt phẳng nên sai số lớn ở két hông, két đỉnh mạn và vách dạng sóng.
- Cấp gỉ ISO 4628-3 và tình trạng lớp phủ theo cách gọi IACS UR Z10.2 (GOOD/FAIR/POOR) là ước lượng từ tỷ lệ diện tích trên ảnh, không thay cho đánh giá theo mẫu chuẩn tại hiện trường.
