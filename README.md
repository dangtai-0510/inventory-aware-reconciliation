# Chọn phương án dự báo theo chi phí tồn kho

Mã nguồn cho nghiên cứu dự báo nhu cầu bán lẻ hỗ trợ ra quyết định nhập hàng. Mỗi phương án dự báo gồm một mô hình nền và một cách hòa giải phân cấp. Nghiên cứu chọn phương án theo **chi phí tồn kho** trong mô phỏng chính sách (R,S) nhiều kỳ, thay vì theo độ chính xác (MASE), rồi đánh giá ngoài mẫu trên giai đoạn sau.

Tác giả: Đặng Đức Tài, TS. Nguyễn Duy Hải (Trường Đại học Phenikaa).

## Phương pháp

- **Dữ liệu:** M5 (Walmart), gộp theo tuần, 4 cửa hàng bang CA. VN2 dùng làm bộ dữ liệu thứ hai.
- **Cây phân cấp (riêng cho từng nhóm hàng):** nhóm hàng → nhóm hàng × cửa hàng → mặt hàng → mặt hàng × cửa hàng. Tầng đáy có 12.196 chuỗi và là nơi đặt hàng.
- **Mô hình nền:**
  - MA 4 tuần.
  - SES (đối chứng đơn giản).
  - AutoETS: mùa vụ theo tuần trong năm ở các tầng tổng; TSB cho mặt hàng bán thưa.
  - XGBoost: dùng giá, giảm giá, sự kiện, SNAP và lịch.
  - DeepAR.
- **Hòa giải:** BU, MinT-OLS, MinT-WLS, MinT-shrink.
- **Tồn kho:**
  - Chính sách (R,S), thiếu hàng thì mất doanh số.
  - Mức tồn đích S = (L+1)F + kσ, với k chọn để chi phí thấp nhất.
  - 6 kịch bản: lead time L ∈ {1, 2} tuần × tỷ lệ chi phí thiếu hàng / lưu kho b/h ∈ {1, 5, 10}.
- **Chia thời gian:**
  - Học mô hình: tuần ≤ 176.
  - Kiểm định (chọn phương án): tuần 177–228.
  - Kiểm tra (đánh giá cuối): tuần 229–280.

## Cấu trúc thư mục

```
data/                                # không có trên GitHub, tải theo hướng dẫn bên dưới
  m5/
  kaggle_store_item/
  vn2/
tuan1_eda_m5_kaggle.ipynb            # Tuần 1: EDA so sánh M5 và Kaggle Store Item
tuan2_3_autoets.ipynb                # Tuần 2–3: 4 mô hình nền, hòa giải, chi phí tồn kho; thử DeepAR/LSTM
tuan4_hoa_giai_lai_ngoai_mau.ipynb   # Tuần 4: trước/sau hòa giải, bias và Fill Rate, mô hình lai, kiểm chứng ngoài mẫu
tuan5_kiem_chung.ipynb               # Tuần 5: kiểm toán dữ liệu, giao thức chọn mô hình, bootstrap ghép cặp, kiểm định cuốn chiếu, bias 4 cấu hình, độ nhạy
requirements.txt
```

## Dữ liệu

Dữ liệu không được đưa lên kho này. Tải từ trang chính thức (cần đăng nhập và chấp nhận điều lệ cuộc thi):

1. **M5 Forecasting – Accuracy** (Walmart): https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
   Đặt `sales_train_evaluation.csv`, `calendar.csv` và `sell_prices.csv` vào `data/m5/`.
   Notebook từ tuần 2 cần thêm `sales_test_evaluation.csv` (doanh số thật 28 ngày cuối, ngày 1942–1969). File này có trong gói `m5.zip` của Nixtla, cùng các file trên: https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip
2. **Store Item Demand Forecasting Challenge** (chỉ dùng ở tuần 1): https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data
   Đặt `train.csv` vào `data/kaggle_store_item/`.
3. **VN2 Inventory Planning Challenge**: https://www.datasource.ai/en/home/data-science-competitions-for-startups/vn2-inventory-planning-challenge/description
   Đặt các file Master, In Stock, Initial State, Sales (tuần 0–8) và Submission Template vào `data/vn2/`.

## Chạy lại

```
pip install -r requirements.txt
jupyter notebook
```

Mở các notebook theo thứ tự tuần.

Chạy đủ notebook tuần 4 mất khoảng 30 phút trên CPU. DeepAR được lưu đệm vào `data/tam_deepar_tuan4.npz`, nên các lần chạy sau nhanh hơn. Notebook tuần 5 dùng lại dự báo tuần 4: lần đầu tự chạy lại phần dự báo và lưu vào `data/tam_du_bao_tuan4.npz` (khoảng 300 MB). Notebook tuần 5 chạy khoảng 8–10 phút sau khi đã có dự báo, và lưu bảng chi phí từng mặt hàng × cửa hàng × tuần × kịch bản vào `data/ket_qua_tuan5/` (định dạng parquet). Muốn chạy thử nhanh notebook tuần 4 trên 2 nhóm hàng thì đặt biến môi trường `NHANH=1` trước khi mở Jupyter.

## Tiến độ

- [x] Tuần 1: EDA, gộp theo tuần, phân cấp, phân loại Syntetos–Boylan.
- [x] Tuần 2–3: mô hình nền MA, SES, AutoETS, XGBoost; hòa giải; mô phỏng tồn kho (R,S); thử DeepAR và LSTM.
- [x] Tuần 4: so sánh trước/sau hòa giải; phân tích bias, chi phí lưu kho, chi phí thiếu hàng và Fill Rate; mô hình lai tối ưu theo sai số và theo chi phí; kiểm chứng trên tập kiểm tra.
- [x] Tuần 5: kiểm toán dữ liệu; giao thức chọn mô hình theo chi phí và theo sai số; bootstrap ghép cặp 5.000 lần; kiểm định cuốn chiếu; kiểm định bias bằng 4 cấu hình; độ nhạy 18 kịch bản và so sánh ở cùng fill rate.
- [ ] Tiếp theo: khóa giao thức, rồi xác nhận một lần trên TX, WI và VN2.
