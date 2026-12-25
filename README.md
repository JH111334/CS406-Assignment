# CS406-Assignment

Hoàng Nguyễn Minh Khang · 24520735

## BTTH5 · Phát hiện đeo khẩu trang

[Đề bài](BTTH5/%C4%90%E1%BB%81%20b%C3%A0i/Lab-05.png) · [Mã nguồn](BTTH5/24520735_HoangNguyenMinhKhang.py) · [Báo cáo](BTTH5/24520735_HoangNguyenMinhKhang.pdf) · [Trọng số](BTTH5/artifacts/best.pt) · [Kết quả](BTTH5/artifacts)

YOLO11n phát hiện khuôn mặt và phân loại `with_mask`, `without_mask`. Trên 113 ảnh test với 432 khuôn mặt, mô hình đạt mAP50 0,909 và mAP50–95 0,645.

![Nhãn gốc và dự đoán trên ảnh test](BTTH5/artifacts/demo.png)

## Chạy trên Kaggle T4

1. Gắn [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) và bật Internet. Danh sách [splits.csv](BTTH5/artifacts/splits.csv) chứa mã SHA-256 của 753 ảnh đã đối chiếu với [dữ liệu học phần](https://drive.google.com/file/d/1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF/view).
2. Cài `pip install ultralytics==8.4.60` và chạy `24520735_HoangNguyenMinhKhang.py` trong phiên mới.
3. Xem đường học trong `artifacts/train`, ma trận nhầm lẫn và ảnh dự đoán trong `artifacts/test`.

[results.csv](BTTH5/artifacts/results.csv) ghi kết quả theo epoch trên train và validation. [test_metrics.json](BTTH5/artifacts/test_metrics.json) ghi điểm test từ log Kaggle, làm tròn đến ba chữ số thập phân. Hai ảnh `val_batch0` trong repo thuộc lượt chấm test với checkpoint ở epoch 77.
