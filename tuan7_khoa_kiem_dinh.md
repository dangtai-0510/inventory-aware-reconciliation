# Bảy kiểm định độ vững – khóa ngày 24/12/2026, ghi trước khi chạy

Mục đích: thử xem ba kết luận của bài có đứng vững không. Không thêm phương pháp mới. Xong bộ này thì dừng thực nghiệm.
CA, TX, WI, VN2 đều đã được xem, nên đây là kiểm tra độ vững, không phải kiểm chứng trên dữ liệu mới.

Dùng chung: lượng tồn cần ở cùng fill rate 85/90/95%, L = 1, 2 (VN2: L = 2), trung bình các trường hợp, bootstrap ghép cặp 5.000 lần, KTC 95%. h* là cách hòa giải quy trình gốc đã chọn.

1. **Seed.** XGBoost với seed 0–4 trên CA, TX, WI. *Đạt* nếu ở cả 5 seed và cả 3 bang: phần đóng góp của mô hình có KTC không chứa 0 và lớn nhất trong ba phần; phần của hòa giải có KTC nằm trong ±1%.
2. **Thuật toán hay dữ liệu thêm.** XGBoost bỏ giá, giảm giá, SNAP, sự kiện (`không biến ngoài`); và bỏ thêm doanh số cùng tuần năm trước, tuần trong năm, tháng (`chỉ doanh số gần đây`, cùng loại thông tin với SES). Chia mức giảm tồn từ SES sang XGBoost đầy đủ thành ba bước nối tiếp, cùng h*, cùng kσ: SES -> chỉ doanh số gần đây -> thêm mùa vụ -> thêm biến ngoài.
   *Kết luận "chủ yếu nhờ thuật toán học chung"* nếu bước 1 có KTC dưới 0 và chiếm trên 50% tổng mức giảm. *"Chủ yếu nhờ dữ liệu thêm"* nếu bước 3 chiếm trên 50%. Còn lại: ghi là cả hai.
3. **Hòa giải với từng mô hình.** SES, AutoETS, DeepAR, XGBoost, kσ: cách hòa giải tốt nhất trên tập chọn so với BU. *Đạt* nếu KTC nằm trong ±1% với cả 4 mô hình; nếu không, nêu rõ mô hình nào hưởng lợi.
4. **Hai nửa tập đánh giá.** Tuần 229–254 và 255–280 (VN2: 113–138, 139–164), khối bootstrap 2 tuần. *Đạt* nếu ở cả hai nửa mô hình vẫn là phần lớn nhất và hòa giải có ước lượng trong ±1%.
5. **Điểm đầu.** Thay SES bằng MA4 và AutoETS. *Đạt* nếu mô hình vẫn là phần lớn nhất và hòa giải có KTC trong ±1%.
6. **Cách tính σ.** σ từ 26 tuần thay cho 52 tuần. *Đạt* nếu chênh lệch "số tuần bán so với kσ" giữa SES và XGBoost vẫn có KTC trên 0.
7. **Mô phỏng.** Viết lại độc lập bằng numpy từ mô tả chính sách, không dùng lại code cũ. *Đạt* nếu tồn và thiếu khớp từng chuỗi, từng tuần.

Kết quả nào không đạt cũng được báo cáo và câu kết luận trong bài được sửa theo.
