# Khóa cách làm Favorita – 24/12/2026, ghi TRƯỚC khi có dữ liệu

Favorita chưa từng được chạy trong nghiên cứu này, nên đây là lần kiểm chứng ngoài mẫu đầu tiên trên dữ liệu chưa xem. Chạy một lần, không chỉnh sau khi thấy kết quả tồn kho, kết quả xấu vẫn báo cáo.

## Dữ liệu
- Corporación Favorita Grocery Sales Forecasting (Kaggle). Các cửa hàng ở Guayaquil, chọn trước khi nhìn dữ liệu. Gộp tuần thứ Hai–Chủ nhật, tuần 0–239 (07/01/2013–13/08/2017). Doanh số âm (trả lại) tính là 0.
- Bộ này không ghi dòng bằng 0, không có giá, không có cờ hết hàng. Tuần không có dòng coi là bán 0.
- Chuỗi mặt hàng × cửa hàng được đưa vào nếu có bán ít nhất một lần trong 13 tuần ngay trước tập chọn (tuần 123–135). Chỉ dùng thông tin trước tập chọn.
- Tại đầu tuần t, hàng không bán được gì trong 13 tuần trước đó coi là ngừng bán: dự báo 0 với mọi phương pháp.

## Mốc thời gian (cùng cấu trúc với M5)
Học tới trước tuần 100 -> dự báo tuần 100–135 (tính σ và W); học tới trước 136 -> tập chọn 136–187; học tới trước 188 -> tập đánh giá 188–239. Tuần đặt hàng cuối chỉ cần doanh số trong 52 tuần đánh giá.

## Mô hình và chính sách
- SES, XGBoost, LightGBM Tweedie; tham số giữ nguyên như M5. Biến của XGBoost, LightGBM: như M5, thay giá bằng số ngày khuyến mãi của tuần đặt hàng, thay sự kiện bằng ngày lễ toàn quốc; không có SNAP.
- Cây: nhóm hàng (family) -> nhóm hàng × cửa hàng -> mặt hàng -> mặt hàng × cửa hàng. BU, OLS, WLS, MinT-shrink.
- (R,S), R = 1, L = 1, 2, mất doanh số; số tuần bán và kσ; fill rate 85/90/95%; bootstrap 5.000 lần, cụm mặt hàng × khối 4 tuần.

## Giả thuyết
- **F1.** Mô hình đóng góp nhiều nhất trong ba phần (Shapley, SES + BU + số tuần bán -> XGBoost + h* + kσ), KTC không chứa 0.
- **F2.** Phần đóng góp của hòa giải có KTC nằm trong ±1%. Báo cáo thêm hòa giải riêng với XGBoost.
- **F3.** Số tuần bán so với kσ: chênh lệch giữa SES và XGBoost có KTC trên 0.
- **F4.** Quy tắc chuyển phương án (ngưỡng 1%) giữ ít nhất 90% lợi ích của "chọn hết".

h* là cách hòa giải của XGBoost + kσ rẻ nhất trên tập chọn. LightGBM chỉ để so sánh, không dùng cho F1–F4. Nếu dữ liệu có lỗi buộc phải đổi cách làm, ghi rõ đổi gì và vì sao, trước khi tính tồn kho.

## Sửa trước khi nhận dữ liệu (24/12/2026)
- **Khuyến mãi:** file gốc chỉ có dòng cho ngày có bán, nên số ngày khuyến mãi của tuần t chứa thông tin doanh số tuần t. Đổi thành khuyến mãi của tuần t−1 và trung bình 4 tuần trước t.
- **Ngày lễ:** chỉ dùng ngày toàn quốc đã biết trước; bỏ ngày làm bù, ngày lễ đã dời và các dòng về động đất (Terremoto), vì không biết trước được.
- **MinT-shrink:** tính bằng công thức hạng thấp tương đương vì nhóm hàng lớn có thể gần 10.000 nút; đối chiếu với cách tính cũ trên M5-TX trước khi dùng.
