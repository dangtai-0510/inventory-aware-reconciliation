# Khóa phép thử chạy trọn quy trình ra quyết định

Ghi ngày 25/12/2026, **trước khi chạy**, theo góp ý của thầy: chuẩn hóa công thức, tiêu chí chọn và điều kiện áp dụng. Dùng lại dự báo đã lưu, không học mô hình mới. Các bước của quy trình được rút ra từ chính dữ liệu M5 này, nên đây là kiểm tra tính nhất quán, không phải kiểm chứng độc lập.

## Quy trình (chỉ dùng dữ liệu người quản lý nhìn thấy)
1. Nếu có tuần kho về 0: bù nhu cầu bằng kỳ vọng có điều kiện E[D | D ≥ số bán được], học lại SES và XGBoost.
2. Bắt đầu từ SES + BU + số tuần bán. Mỗi vòng thử đổi đúng một yếu tố (mô hình: SES, XGBoost; hòa giải: BU, OLS, WLS, MinT-shrink; mức nhập: số tuần bán, kσ). Chỉ đổi khi lượng hàng ở cùng fill rate trên tập chọn giảm ít nhất 1% và KTC 95% nằm hẳn dưới 0.
3. Tham số (c hoặc k): giá trị rẻ nhất đạt fill rate yêu cầu trên tập chọn.

## So sánh (M5 CA, TX, WI; 0, 10, 20% số tuần bị hụt; L = 1, 2; yêu cầu 85, 90, 95%)
- **A, cách đơn giản:** SES + BU + số tuần bán, tham số chỉnh trên doanh số chưa bù.
- **B, quy trình thiếu bước 1.** Ở mức 0%, B và C trùng nhau.
- **C, quy trình đủ.**

Chấm trên tuần 229–280 bằng nhu cầu thật.

## Tiêu chí
- **E1:** ở cùng fill rate thật, C cần ít hàng hơn A, KTC 95% nằm dưới 0 ở cả ba bang và cả ba mức.
- **E2:** ở mức 10% và 20%, khoảng hụt trung bình so với fill rate yêu cầu của C nhỏ hơn của B ở cả ba bang.
- Báo thêm, không có tiêu chí: phương án mà C chọn; C so với B ở cùng fill rate thật; tỷ lệ tuần kho về 0 (thứ người quản lý đếm được) ứng với từng mức hụt thật.

Báo cáo cả khi không đạt.
