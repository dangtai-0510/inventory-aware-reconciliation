# Tuần 7 – Khóa bốn phân tích bổ sung

Ghi ngày 25/12/2026, trước khi chạy. Bốn phần này trả lời các điểm yếu đã biết của bài, làm **sau** khi đã xem kết quả giả lập hết hàng, nên báo cáo là phân tích bổ sung. Không thêm mô hình mới, không chỉnh tham số.

## X1. Ghi lại lúc hết hàng thì lấy lại được bao nhiêu?
- Như phép thử hết hàng trên M5 (mức 10% và 20%), nhưng người quản lý **biết tuần nào kho về 0** (kể cả tuần bán vừa hết, vì ngoài thực tế không phân biệt được).
- Các tuần đó được bù: doanh số = max(doanh số ghi được, trung bình 8 tuần còn hàng gần nhất trước đó). Giống cách đã dùng cho VN2. Sau đó học lại SES, XGBoost, hòa giải, σ và chọn phương án trên số đã bù.
- **Tiêu chí:** chi phí thật của cách chọn theo chi phí (b/h = 9, 19, 99, trung bình CA, TX, WI, L = 1, 2) giảm so với không bù, khoảng tin cậy 95% không chứa 0, ở cả hai mức.
- Báo thêm: phần suy giảm lấy lại được, fill rate thật, bias, chênh lệch số tuần bán so với kσ.

## X2. LightGBM khi có hết hàng
- Học lại LightGBM Tweedie (tham số cũ) ở mức 10% và 20%, không biết tuần hết hàng. So lượng hàng với XGBoost ở cùng fill rate thật; hòa giải của mỗi mô hình chọn trên doanh số nhìn thấy. Chỉ mô tả.

## X3. Mức dự trữ k riêng cho từng nhóm hàng
- M5, không hết hàng, XGBoost + hòa giải được chọn, yêu cầu 85, 90, 95%, L = 1, 2. Với mỗi nhóm hàng, lấy k nhỏ nhất đạt yêu cầu trên tập chọn; so với một k chung.
- **Tiêu chí:** fill rate của nhóm thấp nhất trên tập đánh giá cao hơn khi dùng k riêng, ở cả ba bang. Báo thêm lượng hàng phải trả so với k chung **ở cùng fill rate toàn bộ**.

## X4. Chi phí đặt hàng
- Đếm số lần đặt hàng của bốn phương án (SES, XGBoost × số tuần bán, kσ; BU) ở cùng fill rate thật trên M5 và Favorita. Cộng chi phí mỗi lần đặt K = 1, 5, 20 lần chi phí giữ một đơn vị trong một tuần.
- **Tiêu chí:** XGBoost vẫn rẻ hơn SES ở mọi K, với cùng cách đặt mức nhập. Chính sách không được tối ưu theo K, đây chỉ là kiểm tra độ nhạy.

### Bổ sung cho X1 lúc 07:51, trước khi có kết quả chi phí nào
Mới thấy một con số đầu vào: ở CA mức 10%, cách bù trên gần như không lấy lại được doanh số (tổng từ −5,8% lên −5,5% so với nhu cầu thật), vì hết hàng rơi vào tuần bán chạy nên trung bình các tuần còn hàng thấp hơn. Vì vậy thử thêm **cách bù thứ hai**, dựa trên ý tưởng quen thuộc về nhu cầu bị chặn:
- Tuần kho về 0 chỉ cho biết nhu cầu **ít nhất** bằng số bán được. Thay bằng kỳ vọng có điều kiện E[D | D ≥ số bán được], với D theo phân phối nhị thức âm (Poisson nếu phương sai không vượt trung bình).
- Trung bình và phương sai lấy từ 13 và 26 tuần trên kệ trước đó, trong đó các tuần đã bù dùng số đã bù. Tỷ số phương sai/trung bình giới hạn trong [1; 5].
- Tham số đặt một lần như trên, không dò. Báo cáo **cả hai** cách bù; tiêu chí X1 xét riêng cho từng cách.
