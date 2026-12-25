# CS406-Assignment

Hoàng Nguyễn Minh Khang · 24520735

| Bài | Bài làm | Đề bài và kết quả |
| --- | --- | --- |
| BTTH1 | [PIL và OpenCV](BTTH1/24520735-HoangNguyenMinhKhang.ipynb) | [Đề bài](BTTH1/%C4%90%E1%BB%81%20b%C3%A0i) · [Kết quả](BTTH1/%C4%90%E1%BB%81%20b%C3%A0i/Results) |
| BTTH2 | [Truy vấn ảnh bằng histogram](BTTH2/24520735-HoangNguyenMinhKhang.ipynb) | [Đề bài](BTTH2/%C4%90%E1%BB%81%20b%C3%A0i) · [Kết quả](BTTH2/%C4%90%E1%BB%81%20b%C3%A0i/Results) |
| BTTH3 | [Lọc ảnh và phát hiện biên](BTTH3/24520735-HoangNguyenMinhKhang.ipynb) | [Đề bài](BTTH3/%C4%90%E1%BB%81%20b%C3%A0i) · [Kết quả](BTTH3/%C4%90%E1%BB%81%20b%C3%A0i/Results) |
| BTTH4 | [Facial Keypoints](BTTH4/24520735-HoangNguyenMinhKhang.ipynb) | [Đề bài](BTTH4/%C4%90%E1%BB%81%20b%C3%A0i) · [Kết quả](BTTH4/%C4%90%E1%BB%81%20b%C3%A0i/Results) |
| BTTH5 | [Phát hiện đeo khẩu trang](BTTH5/24520735_HoangNguyenMinhKhang.py) | [Đề bài](BTTH5/%C4%90%E1%BB%81%20b%C3%A0i) · [Kết quả](BTTH5/artifacts) |

## Chạy các bài thực hành

Cài thư viện bằng `python -m pip install -r requirements.in`. Mở notebook từ thư mục của từng bài.

- **BTTH1** gồm bốn phần PIL và OpenCV. Câu cuối mỗi phần có hình ngay trong notebook. Các hình minh họa còn lại nằm trong [Results](BTTH1/%C4%90%E1%BB%81%20b%C3%A0i/Results).
- **BTTH2** dùng `dataset.zip` của học phần đặt trong `BTTH2`, gồm `seg/` và `seg_test/`. [Bảng xếp hạng](BTTH2/%C4%90%E1%BB%81%20b%C3%A0i/Results/rankings.csv) lưu 10 kết quả cho mỗi ảnh trong 3.000 ảnh truy vấn. Notebook ghi các ảnh vào `Result/` khi chạy.
- **BTTH3** chạy `streamlit run app.py` từ `BTTH3` để tải ảnh lên và so sánh các bộ lọc.
- **BTTH4** dùng `KeyFacialPoints.csv` của học phần đặt trong `BTTH4`. [COREMODULES](BTTH4/COREMODULES.ipynb) chứa các hàm chính. [Kết quả](BTTH4/%C4%90%E1%BB%81%20b%C3%A0i/Results/Results.md) gồm bốn thí nghiệm và đánh giá trên 428 ảnh test.

Bản đề BTTH1 giữ câu hỏi từ bốn notebook thực hành. [Đề BTTH4](BTTH4/%C4%90%E1%BB%81%20b%C3%A0i/KeyFacialPointsDetection-Minitask.ipynb) gồm 82 ô với 7 hình nhúng gốc.

## BTTH5 · Phát hiện đeo khẩu trang

[Đề bài](BTTH5/%C4%90%E1%BB%81%20b%C3%A0i/Lab-05.png) · [Mã nguồn](BTTH5/24520735_HoangNguyenMinhKhang.py) · [Báo cáo](BTTH5/24520735_HoangNguyenMinhKhang.pdf) · [Trọng số](BTTH5/artifacts/best.pt) · [Kết quả](BTTH5/artifacts)

YOLO11n phát hiện khuôn mặt và phân loại `with_mask`, `without_mask`. Trên 113 ảnh test với 432 khuôn mặt, mô hình đạt mAP50 0,909 và mAP50–95 0,645.

![Nhãn gốc và dự đoán trên ảnh test](BTTH5/artifacts/demo.png)

### Chạy trên Kaggle T4

1. Gắn [Face Mask Detection](https://www.kaggle.com/datasets/andrewmvd/face-mask-detection) và bật Internet. Danh sách [splits.csv](BTTH5/artifacts/splits.csv) chứa mã SHA-256 của 753 ảnh đã đối chiếu với [dữ liệu học phần](https://drive.google.com/file/d/1nng7lMDXqTT4Hrmje0BCSf5nq-9jc3QF/view).
2. Cài `pip install ultralytics==8.4.60` và chạy `24520735_HoangNguyenMinhKhang.py` trong phiên mới.
3. Xem đường học trong `artifacts/train`, ma trận nhầm lẫn và ảnh dự đoán trong `artifacts/test`.

[results.csv](BTTH5/artifacts/results.csv) ghi kết quả theo epoch trên train và validation. [test_metrics.json](BTTH5/artifacts/test_metrics.json) ghi điểm test từ log Kaggle, làm tròn đến ba chữ số thập phân. Hai ảnh `val_batch0` trong repo thuộc lượt chấm test với checkpoint ở epoch 77.
