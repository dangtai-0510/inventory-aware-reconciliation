# Tuần 7 – Khóa kiểm định bổ sung trên FreshRetailNet-50K

Ghi ngày 24/12/2026, lúc 23:00. Trước khi ghi, mới xem cấu trúc file: số dòng, ngày, ý nghĩa cột, tỷ lệ ngày thiếu hàng (44% số ngày có ít nhất một giờ hết hàng trong khung 6–22 giờ). Chưa tính kết quả nào dưới đây.

## Mục tiêu
Kiểm tra độ tin cậy của phép thử giả lập trên M5, theo yêu cầu của thầy. Không phải tìm bộ dữ liệu cho kết quả đẹp hơn. Không tính chi phí tồn kho và fill rate: chỉ có 90 ngày học và 7 ngày kiểm tra, lại là hàng tươi.

## Kiểm định A – Hết hàng thật có rơi vào ngày bán chạy không?
- Với mỗi chuỗi: nhịp bán của một ngày = doanh số trong các giờ **còn hàng** (6–22 giờ) chia cho mức kỳ vọng của đúng các giờ đó. Kỳ vọng = trung bình ngày của chuỗi trong các ngày đủ hàng × tỷ trọng từng giờ của nhóm hàng (tính trên ngày đủ hàng).
- So nhịp bán của ngày có hết hàng (còn hàng ít nhất 4 giờ) với ngày đủ hàng, trong cùng chuỗi. Chỉ dùng chuỗi có ít nhất 14 ngày đủ hàng và 5 ngày hết hàng.
- **A1 (tiêu chí):** nhịp bán ngày hết hàng cao hơn ngày đủ hàng, khoảng tin cậy 95% (bootstrap theo sản phẩm) không chứa 0. Nếu không đạt thì giả định "hết hàng rơi vào lúc bán chạy" ở M5 không được dữ liệu này ủng hộ.
- Báo thêm: ước lượng phần doanh số bị mất, để so với các mức giả lập 5, 10, 20%.

## Kiểm định B – Thứ tự SES và XGBoost có giữ nguyên trên ngày đủ hàng không?
- Dự báo theo ngày, 7 ngày tới, ba lần cuốn chiếu: đứng ở cuối ngày 76, 83 và 90.
- SES: chọn hệ số trơn như cũ, có nhân hệ số ngày trong tuần của nhóm hàng (để không thiệt cho SES vì dữ liệu theo ngày). XGBoost: giữ nguyên tham số của bài; biến gồm doanh số gần đây, ngày trong tuần, giảm giá, khuyến mãi, ngày lễ. Không cho mô hình biết cột hết hàng, giống M5.
- Sai số = tổng |thực tế − dự báo| / tổng thực tế, tính riêng trên (i) mọi ngày và (ii) chỉ những ngày đủ hàng cả ngày.
- **B1 (tiêu chí):** trên ngày đủ hàng, XGBoost sai ít hơn SES, khoảng tin cậy 95% không chứa 0.
- **B2 (tiêu chí):** thứ tự hai mô hình giống nhau ở (i) và (ii).
- Báo thêm: bias của hai mô hình trên ngày đủ hàng, tức là dự báo học từ doanh số bị hụt thấp hơn nhu cầu bao nhiêu.
- Hạn chế biết trước: ngày đủ hàng là mẫu đã bị chọn (có thể là ngày bán ít hơn), nên bias đo được có thể thấp hơn thực tế.

Chạy một lần, báo cáo cả khi không đạt.

## Kiểm tra lại A theo góp ý của thầy (24/12, 23:32, SAU khi đã thấy kết quả A1 = +39,8%)
Đây là kiểm tra bổ sung, không thay A1 đã khóa.
- **A3 – ghép chặt:** so doanh số từng giờ với **đúng giờ đó** ở những ngày đủ hàng **của cùng chuỗi, cùng loại ngày** (ngày thường / cuối tuần) và **cùng tình trạng khuyến mãi** (có / không giảm giá hoặc hoạt động khuyến mãi). Bỏ ngày lễ. Mỗi ô cần ít nhất 3 ngày đủ hàng.
- **A4 – khung giờ cố định:** chỉ dùng 6–10 giờ, chỉ xét ngày hết hàng từ 14 giờ trở đi, ghép như A3. Khung giờ không phụ thuộc lúc hết hàng.
- **A5 – hết hàng từ lúc mở cửa:** xem riêng, kiểm tra doanh số ghi trong giờ bị đánh dấu hết hàng, và tính lại khi bỏ giờ đầu tiên sau khi có hàng.
- **Cách diễn giải:** đây là nhịp bán trong giờ còn hàng, **không phải** mức tăng nhu cầu cả ngày.
- Sửa lỗi sau lần chạy đầu của phần kiểm tra lại: cột holiday_flag gồm cả cuối tuần, nên lần đầu đã bỏ nhầm mọi cuối tuần. Lần chạy lại chỉ bỏ ngày lễ rơi vào ngày thường.

## Kết quả (25/12/2026)
- A1 đạt (+39,8%). Sau khi ghép chặt theo góp ý của thầy: A3 +34,7%, A4 +21,6%, hết hàng từ lúc mở cửa +13,0%.
- B1 đạt: trên ngày đủ hàng XGBoost sai ít hơn SES 6,1% [3,8; 8,4]. B2 đạt. Bias trên ngày đủ hàng: SES −5,1%, XGBoost −5,9%.
