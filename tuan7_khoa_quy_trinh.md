# Quy trình khóa trước khi chạy so sánh đối chứng (CA) và VN2 – 23/12/2026

**Câu hỏi chính:** ở CÙNG fill rate đạt được trên test, phương án do quy trình chọn có chi phí thấp hơn các phương pháp hiện có không?

## Phương án của nghiên cứu
Trên tập chọn, trong 20 bộ (5 mô hình × 4 cách hòa giải) và mọi k, lấy bộ rẻ nhất có fill rate ≥ mức yêu cầu (85, 90, 95%). S = tổng dự báo từng tuần của L + R tuần + kσ.

## Phương pháp hiện có dùng để so
1. SES + số tuần bán: S = c × tổng dự báo (cách làm phổ biến, cùng dạng với đối chứng của ban tổ chức VN2)
2. SES + kσ
3. AutoETS + kσ (BU)
4. DeepAR + kσ (BU)
5. LightGBM Tweedie + kσ (cách hòa giải chọn trên tập chọn bằng cùng quy tắc)
6. XGBoost + MinT-shrink + kσ
7. XGBoost phân vị trực tiếp: S = phân vị τ của tổng nhu cầu L + R tuần

## Hai phép đo
- Cùng fill rate: chỉnh k, c hoặc τ của từng phương pháp để fill rate TRÊN TEST đúng bằng 85, 90, 95%, rồi so tồn và chi phí. Đây là so sánh hồi cứu, công bằng về mức phục vụ.
- Vận hành thật: k, c, τ khóa trên tập chọn; ghi fill rate và chi phí trên test.
- Bootstrap ghép cặp 5.000 lần (cụm mặt hàng, khối 4 tuần), KTC 95%, Holm. Không kết luận "tương đương" chỉ vì không có ý nghĩa.

## VN2 (599 chuỗi cửa hàng × sản phẩm, chuỗi bán lẻ khác)
- Giữ nguyên mô hình, tham số, lưới k, quy tắc chọn. Biến không có trong VN2 (giá, SNAP, sự kiện) thì bỏ.
- Cây phân cấp: toàn chuỗi → Department → sản phẩm → sản phẩm × cửa hàng. Tuần hết hàng (cờ In Stock = False) không dùng để học và chấm sai số.
- L = 2, R = 1, b/h = 5 theo luật cuộc thi (lưu kho 0,2; thiếu hàng 1).
- (a) Đánh giá dài: học tới tuần 60, chọn 61–112, đánh giá 113–164 (52 tuần). (b) Luật chính thức: chọn 105–156, đặt 6 đơn, tính điểm bằng bộ mô phỏng của ban tổ chức; so với đối chứng 4.334,0 và đội thắng 3.763,2.
- VN2 đã được xem trong phép thử thăm dò ngày 22/12 (hệ số α, XGBoost/SES/MA4), nên không gọi là dữ liệu chưa từng dùng. Không chỉnh gì sau khi thấy kết quả.

---
# Bổ sung lần 2 – 23/12/2026, sau khi thấy kết quả CA, TRƯỚC khi chạy VN2
- Kết quả CA: XGBoost phân vị trực tiếp cần ít tồn hơn phương án của nghiên cứu 1,9%; LightGBM Tweedie ít hơn 0,7%.
- Vì vậy thêm **quy trình mở rộng**: cùng quy tắc chọn trên tập chọn, nhưng ứng viên gồm 20 bộ cũ + 4 bộ LightGBM + XGBoost phân vị. Trên CA, đây là phân tích bổ sung sau khi đã thấy test nên không được coi là kiểm chứng.
- VN2 là nơi kiểm chứng: chạy cả quy trình gốc (20 bộ) và quy trình mở rộng (25 bộ), báo cáo cả hai dù kết quả thế nào.
