# Cách tách phần đóng góp – khóa ngày 24/12/2026, trước khi xem kết quả tách

Dùng lại dự báo đã lưu của tuần 7, không học lại mô hình. CA và VN2 đã được xem nhiều lần nên đây là phân tích giải thích, không phải kiểm chứng mới. Cùng cách đo này sẽ được giữ nguyên khi chạy TX và WI.

## A. Phần đóng góp ở cùng fill rate
- Điểm đầu: SES + BU + số tuần bán (S = c × tổng dự báo).
- Điểm cuối: phương án quy trình gốc chọn trên tập chọn (mô hình m*, hòa giải h*, S = tổng dự báo + kσ).
- Ba yếu tố: mô hình (SES -> m*), hòa giải (BU -> h*), cách đặt mức nhập (số tuần bán -> kσ). Tính đủ 8 tổ hợp.
- Thước đo: ln(lượng tồn cần để fill rate trên test đúng bằng 85, 90, 95%).
- Đóng góp của mỗi yếu tố = trung bình mức giảm khi đổi yếu tố đó, lấy trên cả 6 thứ tự đổi (giá trị Shapley). Ba phần cộng lại đúng bằng tổng mức giảm.
- Báo cáo thêm: XGBoost + BU, đổi kσ sang phân vị trực tiếp.

## B. Yếu tố nào làm lượng tồn dao động nhiều nhất
- 5 mô hình × 4 hòa giải × 2 cách đặt mức = 40 phương án, cùng fill rate. Chia phương sai của ln(tồn) cho từng yếu tố và phần tương tác.

## C. Chọn sai thì đắt thêm bao nhiêu (tham số khóa trên tập chọn, chi phí đo trên test)
So với phương án quy trình gốc chọn theo chi phí tại đúng b/h:
- sai mô hình: thay m* bằng SES, chỉnh lại k; sai hòa giải: thay h* bằng BU, chỉnh lại k; sai cách đặt mức: thay kσ bằng số tuần bán, chỉnh lại c
- sai mức nhập: giữ nguyên phương án nhưng k tối ưu cho b/h bằng một nửa hoặc gấp đôi giá trị đúng; và k = Φ^-1(b/(b+h)) theo sách
- CA: L = 1, 2; b/h = 1, 9, 19, 99. VN2: L = 2; b/h = 5, 9, 19, 99.

KTC 95% bằng bootstrap ghép cặp 5.000 lần (cụm mặt hàng × khối 4 tuần). Tổ hợp không đạt nổi mức fill rate trên test thì ghi là thiếu, không ngoại suy. Báo cáo mọi kết quả, kể cả khi hòa giải đóng góp gần 0 hoặc âm.
