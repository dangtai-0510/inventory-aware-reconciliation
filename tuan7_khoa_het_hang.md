# Tuần 7 – Khóa phép thử hết hàng trên M5

Ghi ngày 24/12/2026, **trước khi chạy**.

## Câu hỏi
M5 và Favorita không ghi tuần nào hết hàng, nên doanh số được coi là nhu cầu. Nếu một phần doanh số bị hụt vì hết hàng thì kết luận có đổi không?

## Cách làm
1. Coi doanh số gốc của M5 là **nhu cầu thật** (để có cái mà chấm).
2. Tạo doanh số bị hụt bằng một kho giả lập ở từng mặt hàng × cửa hàng: đặt hàng mỗi tuần, chờ 1 tuần, mức nhập S = c × 2 × nhu cầu trung bình 13 tuần trước (làm tròn, ít nhất 1). Bán được = min(nhu cầu, hàng đang có). Hết hàng vì vậy rơi nhiều vào tuần bán chạy, giống thực tế.
3. Hai mức, chỉnh bằng c: khoảng **11%** số tuần trên kệ bị hụt (bằng tỷ lệ của VN2) và khoảng **25%** (tương đương tỷ lệ ngày thiếu hàng ở bộ Rohlik).
4. SES, XGBoost, hòa giải, σ và việc chọn h* **chỉ được nhìn doanh số bị hụt**. Mô hình không được báo tuần nào hết hàng, tức là trường hợp xấu.
5. Đánh giá trên tuần 229–280 bằng **nhu cầu thật**, so ở cùng fill rate 85, 90, 95%, L = 1 và 2, bootstrap như cũ.
6. Chạy cả ba bang CA, TX, WI. Tham số mô hình giữ nguyên. Trước đó chạy lại với doanh số gốc ở CA, dự báo phải trùng kết quả đã lưu.

## Tiêu chí (xét từng bang, từng mức: 6 trường hợp)
- **K1 (chính):** mô hình vẫn đóng góp nhiều nhất và khoảng tin cậy 95% nằm hẳn dưới 0.
- **K2:** đóng góp của hòa giải nằm trong ±1% (ước lượng).
- **K3:** số tuần bán vẫn thiệt hơn kσ với SES nhiều hơn với XGBoost, khoảng tin cậy không chứa 0.

Báo thêm, không có tiêu chí: mức đóng góp thay đổi bao nhiêu so với bản gốc; fill rate thật khi tham số được khóa trên dữ liệu bị hụt.

Chạy một lần, báo cáo cả trường hợp không đạt. Không thêm mô hình, không chỉnh lại sau khi xem kết quả.

## Sửa lúc 22:42, trước khi có kết quả nào của mức bị hụt
Thầy yêu cầu bốn mức có kiểm soát: **0%, 5%, 10%, 20%** số tuần trên kệ bị hụt. Bốn mức này thay cho 11% và 25%.
- Giữa các mức chỉ có hệ số c của kho giả lập thay đổi. Mô hình, tham số, chính sách nhập hàng, nhu cầu thật và cách chấm giữ nguyên.
- Mức 0% là kết quả gốc đã có, dùng làm mốc.
- Tiêu chí K1, K2, K3 giữ nguyên, nay xét trên 9 trường hợp (3 bang × 3 mức 5, 10, 20%).

## Bổ sung lúc 22:45 theo yêu cầu của thầy, vẫn trước khi có kết quả nào của mức bị hụt
**So ba cách chọn phương án** ở từng mức 0, 5, 10, 20%:
1. **Theo MASE:** cặp (mô hình, hòa giải) có MASE thấp nhất trên tập chọn, rồi lấy k rẻ nhất.
2. **Theo chi phí:** cặp và k rẻ nhất trên tập chọn.
3. **Theo chi phí + fill rate:** rẻ nhất trong các phương án có fill rate từ 95% trở lên trên tập chọn.

Danh sách gồm 12 phương án: MA4, SES, XGBoost × BU, OLS, WLS, MinT-shrink (AutoETS và DeepAR không học lại). Mức nhập là kσ. b/h = 9, 19, 99 là chính, b/h = 1 để đối chiếu; L = 1, 2. Khi chọn chỉ nhìn doanh số bị hụt.

**Bốn thước đo,** đều tính trên tập đánh giá bằng nhu cầu thật:
- **Chi phí tồn kho** (lưu kho + thiếu hàng).
- **Fill rate thật.**
- **Sai lệch dự báo:** bias (%) và MASE của phương án được chọn.
- **Mức suy giảm hiệu quả:** chi phí tăng bao nhiêu % và fill rate giảm bao nhiêu điểm so với mức 0% của chính cách chọn đó, khoảng tin cậy 95% từ bootstrap ghép cặp.

Phần này mô tả, không có tiêu chí đạt hay không đạt.

## Bổ sung lúc 22:50 theo yêu cầu của thầy: Favorita và VN2 (trước khi có kết quả nào của mức bị hụt)
Cùng công thức: doanh số quan sát được = MIN(doanh số gốc, hàng kho giả lập đang có), cùng bốn mức, ba cách chọn và bốn thước đo.
- **Favorita** (L = 1, 2; b/h như M5): xét K1, K2, K3 như M5. Kho giả lập tính trên các tuần mặt hàng còn được bán (có bán trong 13 tuần trước).
- **VN2** (L = 2, b/h = 5): chỉ mô tả, vì có 599 chuỗi. Cờ hết hàng có sẵn vẫn dùng như trước; phần hụt giả lập thêm thì mô hình không được báo.
- **FreshRetailNet-50K không dùng:** khoảng 90 ngày, không đủ 52 tuần chọn và 52 tuần đánh giá; hàng tươi không hợp chính sách nhập theo tuần có hàng để lại.

## Ghi lại sau khi có kết quả M5 (25/12, 01:00)
- **K1 không đạt ở 4/9 trường hợp:** CA 20%, TX 10%, TX 20%, WI 20%. Mô hình vẫn giảm lượng tồn 8–12% và khoảng tin cậy luôn dưới 0, nhưng khi hết hàng nhiều thì cách đặt mức nhập đóng góp nhiều hơn mô hình.
- K2 và K3 đạt cả 9 trường hợp.
- Bổ sung sau khi thấy kết quả (mô tả, không có tiêu chí): chênh lệch số tuần bán so với kσ, tính riêng khi đã dùng XGBoost, để biết kết luận "dự báo tốt thì quy tắc đơn giản đủ dùng" còn đúng đến mức hết hàng nào.
- Trục trặc kỹ thuật: lần chạy đầu của Favorita và phần tính kết quả bị dừng do hết bộ nhớ, đã chạy lại từ các file đã lưu với cùng cách làm.
