# Quy tắc chuyển phương án – khóa ngày 24/12/2026, ghi trước khi chạy

Cụ thể hóa bước 5 trong khung nghiên cứu: "chỉ chuyển mô hình nếu lợi ích đủ lớn và ổn định".

**Trung thực:** ngưỡng 1% được đặt SAU khi đã biết hòa giải giúp khoảng 1% với XGBoost trên M5, và cả bốn bộ đều đã được xem. Vì vậy đây là phần thiết kế quy tắc, không phải kiểm chứng mới. Có báo cáo thêm ngưỡng 0,5% và 2%.

## Quy tắc (chỉ dùng tập chọn)
1. Bắt đầu: SES + BU + số tuần bán.
2. Mỗi vòng, thử đổi đúng MỘT yếu tố: mô hình (MA4, SES, AutoETS, XGBoost, DeepAR), hòa giải (BU, OLS, WLS, MinT-shrink) hoặc cách đặt mức nhập (số tuần bán, kσ).
3. Với mỗi cách đổi, tính mức giảm lượng tồn ở đúng fill rate yêu cầu trên tập chọn. Chỉ nhận cách đổi giảm ít nhất 1% VÀ có KTC 95% không chứa 0 (bootstrap ghép cặp 5.000 lần). Nếu nhiều cách đạt, lấy cách giảm nhiều nhất.
4. Lặp lại đến khi không còn cách đổi nào đạt.

## Đánh giá trên test, ở cùng fill rate
- So với "chọn hết": phương án cần ít tồn nhất trên tập chọn trong cả 40 phương án (5 × 4 × 2), không có ngưỡng.
- Phần lợi ích giữ lại = mức giảm ln(tồn) từ điểm bắt đầu đến phương án của quy tắc, chia cho mức giảm đến phương án "chọn hết", trung bình các trường hợp.
- Số yếu tố phải nâng cấp (0–3).
- Vận hành thật: tham số khóa trên tập chọn, fill rate đạt được trên test.

*Đạt* nếu trên từng bang M5, quy tắc giữ lại ít nhất 90% lợi ích VÀ cần nâng cấp ít yếu tố hơn "chọn hết". VN2 báo cáo riêng. Không đạt cũng báo cáo.
