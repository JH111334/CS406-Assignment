# Facial Keypoints

Mô hình dự đoán 15 điểm trên mỗi ảnh. RMSE trên 428 ảnh test đạt **1,615 px**. Trong 100 epoch, epoch 77 có validation loss thấp nhất.

| Cấu hình | Batch | Validation | RMSE validation thấp nhất trong 6 epoch (px) |
| --- | ---: | ---: | ---: |
| Bản gốc | 64 | 5% | 2,394 |
| Bỏ hai MaxPool | 64 | 5% | 10,188 |
| Thêm stage 4 | 64 | 5% | 3,299 |
| Đổi batch và tỉ lệ validation | 128 | 10% | 4,893 |

Ba kiến trúc đầu dùng chung tập validation. Cấu hình cuối thay cả batch và tập validation nên chưa tách được ảnh hưởng của từng thay đổi.

[Điểm dự đoán](predictions.csv) · [Nhãn gốc](test_labels.csv) · [Lịch sử huấn luyện](training_history.csv)

![Kết quả dự đoán](predictions.png)
