# Chọn phương pháp hòa giải dự báo phân cấp theo kết quả tồn kho

Mã nguồn cho nghiên cứu dự báo nhu cầu bán lẻ hỗ trợ ra quyết định nhập hàng: so sánh việc chọn phương pháp hòa giải dự báo phân cấp (bottom-up, top-down, MinT) theo sai số dự báo và theo kết quả mô phỏng chính sách tồn kho (R,S) nhiều kỳ.

Tác giả: Đặng Đức Tài, TS. Nguyễn Duy Hải (Trường Đại học Phenikaa).

## Cấu trúc thư mục

```
data/                        # không có trên GitHub, tải theo hướng dẫn bên dưới
  m5/
  kaggle_store_item/
tuan1_eda_m5_kaggle.ipynb    # Tuần 1: EDA so sánh M5 và Kaggle Store Item
requirements.txt
```

## Dữ liệu

Dữ liệu không được đưa lên kho này. Tải từ trang chính thức (cần đăng nhập Kaggle và chấp nhận điều lệ cuộc thi):

1. **M5 Forecasting – Accuracy** (Walmart): https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
   Đặt `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv` vào `data/m5/`.
2. **Store Item Demand Forecasting Challenge**: https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data
   Đặt `train.csv` vào `data/kaggle_store_item/`.

## Chạy lại

```
pip install -r requirements.txt
jupyter notebook tuan1_eda_m5_kaggle.ipynb
```

## Tiến độ

- [x] Tuần 1: EDA, gộp theo tuần, phân cấp, phân loại Syntetos–Boylan
- [ ] Tuần 2: chọn tập con M5 và cấu trúc phân cấp
