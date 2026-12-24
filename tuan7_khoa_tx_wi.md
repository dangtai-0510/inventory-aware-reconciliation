# Khóa cách làm TX và WI – 24/12/2026, ghi trước khi chạy

Hai giả thuyết dưới đây rút ra SAU khi xem kết quả tách đóng góp trên CA và VN2. TX và WI là nơi thử lại, chạy một lần, không chỉnh gì sau khi thấy kết quả.

**Trung thực về dữ liệu:** TX và WI đã được xem trong phép thử ngày 22/12 (hệ số α, dự báo bản cũ), nên không gọi là dữ liệu chưa từng dùng.

## Giữ nguyên như CA
Mốc học, 5 mô hình × 4 cách hòa giải, LightGBM Tweedie, XGBoost phân vị, mọi tham số, seed 0, tập chọn 177–228, đánh giá 229–280, L = 1, 2, fill rate 85/90/95%, bootstrap 5.000 lần. Chỉ đổi: mã bang, 3 cửa hàng thay vì 4, ngày phát SNAP của từng bang.

## Giả thuyết
- **H1 – hòa giải gần như không giúp tồn kho.** Đúng nếu KTC 95% của phần đóng góp hòa giải (trung bình 6 trường hợp, cách tách A) nằm trọn trong ±1%.
- **H2 – dự báo tốt thì quy tắc đơn giản đủ dùng.** Lượng tồn của số tuần bán so với kσ, cùng dự báo, cùng fill rate, trung bình 6 trường hợp:
  - H2a: với SES + BU, số tuần bán cần nhiều hơn (cận dưới KTC > 0)
  - H2b: với XGBoost + h*, số tuần bán cần không quá 1% nhiều hơn (cận trên KTC < +1%)
  - H2c: chênh lệch giữa hai mức trên khác 0 (cận dưới KTC > 0)
- **H3 – mô hình đóng góp nhiều nhất** trong ba phần, KTC không chứa 0.

Mỗi giả thuyết xét riêng cho TX và WI. Ghi "không ủng hộ" nếu không đạt, kể cả khi điểm ước lượng cùng chiều. h* là cách hòa giải quy trình gốc chọn trên tập chọn; nếu quy trình gốc không chọn XGBoost thì h* là cách hòa giải rẻ nhất của XGBoost + kσ trên tập chọn.
Báo cáo thêm bảng cùng fill rate với các đối chứng như tuần 7.
