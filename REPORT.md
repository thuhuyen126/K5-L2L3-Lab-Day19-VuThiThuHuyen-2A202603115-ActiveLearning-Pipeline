# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (dùng nhất quán ở các phase).
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh; 87 car, 6 truck, 10 pedestrian.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: Tôi dùng danh sách round0 gồm 20 ảnh từ 7 đoạn ghi (R01, R02, R03, R07, R08, R09, R10) để tập train ban đầu có độ phủ nhiều đoạn ghi. Hồ sơ hiện tại không lưu seed hoặc ID nào tôi đã đổi thủ công.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): N/A — hồ sơ không ghi quy ước bổ sung; áp dụng hướng dẫn gán nhãn chung.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.615 | 0.806 | 0.767 | 0.786 | 0.873 | 0.178 | 0.792 |
| round0 | 20 | 0.630 | 0.793 | 0.854 | 0.822 | 0.887 | 0.483 | 0.521 |
| round1 | 35 | 0.734 | 0.825 | 0.913 | 0.866 | 0.917 | 0.633 | 0.653 |
| round2 | 50 | 0.689 | 0.817 | 0.913 | 0.862 | 0.922 | 0.444 | 0.701 |

Tất cả các phase dùng cùng 30 ảnh test và cùng mã SHA-256 của nhãn test. Round1 có mAP50 cao nhất; round2 giảm 0.045 so với round1 nhưng vẫn cao hơn baseline 0.074.

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 36 / 19 / 4 / 7 / 10 | `d19_060.jpg`: điểm bất định 0.9500, cao nhất trong các ảnh được chọn cho round1; có 11 box với confidence trên 0.05. |
| round2 | 15 / 15 | 38 / 8 / 0 / 6 / 5 | `d19_237.jpg`: điểm bất định 0.7908, cao nhất trong các ảnh được chọn cho round2; có 8 box với confidence trên 0.05. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

Scores lưu điểm bất định tổng hợp chứ không lưu nguyên nhân theo từng box; vì vậy hai ID trên được nêu theo điểm số, không suy đoán thêm về box cụ thể mà model phân vân.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): mAP50 tăng từ 0.615 ở baseline lên 0.630 ở round0 và đạt 0.734 ở round1, sau đó giảm còn 0.689 ở round2. So với baseline, round2 cải thiện AP50 car từ 0.873 lên 0.922 và truck từ 0.178 lên 0.444; pedestrian giảm từ 0.792 xuống 0.701.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Truck cải thiện nhiều nhất so với baseline (+0.266 AP50), nhưng chỉ có 6 box ground truth trong test nên chỉ số dễ dao động. Car tăng đều qua các phase (0.873 → 0.887 → 0.917 → 0.922). Pedestrian giảm ở round0 (0.521), rồi phục hồi ở round1/round2 (0.653/0.701) nhưng chưa bằng baseline. Round2 giảm AP50 truck từ 0.633 xuống 0.444; với số mẫu truck ít, thay đổi này chưa đủ để kết luận nguyên nhân chắc chắn.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi): ở `d19_042.jpg`, model round2 bỏ sót box `truck` (FN); box ground truth nhỏ và ở xa, có thể khó phát hiện. Ở `d19_024.jpg`, một dự đoán `truck` có confidence 0.3519 chỉ đạt IoU 0.386 với box ground truth, dưới ngưỡng 0.50 nên bị tính là FP; một dự đoán khác trên cùng xe đạt IoU 0.897. Khả năng là model tạo box trùng/lệch trên xe tải.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 có 20 ảnh; round1 và round2 mỗi vòng có 15 ảnh do model chọn theo độ bất định. Không ảnh nào trong hai danh sách model chọn trùng với round0 hoặc vòng model trước, tức có thêm 30 ảnh mới. Vòng 0 phủ 7 đoạn ghi; round1 tập trung hơn vào 4 đoạn (6/15 ảnh từ R07), còn round2 có ảnh từ 7 đoạn ghi.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test chỉ có 30 ảnh từ ba đoạn ghi; nhãn có 87 car, 6 truck và 10 pedestrian nên các lớp mất cân bằng, đặc biệt AP50 truck có thể biến động mạnh. Kết quả chỉ phản ánh các cảnh trong bộ test nhỏ này, không đại diện chắc chắn cho điều kiện đường sá hoặc dữ liệu khác. Dùng cùng bộ test giúp so sánh các phase nhất quán, nhưng không loại bỏ giới hạn về quy mô và độ đa dạng của mẫu.
- Tôi dừng sau round2, hai vòng active learning bắt buộc đã hoàn thành. Nếu có thêm hai giờ, tôi sẽ thử vòng 3 và tiếp tục rà các lỗi theo ảnh, nhưng vẫn giữ nguyên bộ test và không dùng nó để chọn cấu hình.
