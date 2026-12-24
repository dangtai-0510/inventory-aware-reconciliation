# RQ3, RQ1 và độ vững của Favorita – khóa ngày 24/12/2026, ghi trước khi chạy

Phần này mô tả và bổ sung, không thêm mô hình hay chỉnh tham số. Kết quả tồn kho chung của cả năm bộ đã được xem; kết quả chia theo kiểu nhu cầu, lead time 3 tuần và các phép loại cửa hàng thì chưa.

1. **Kiểu nhu cầu (RQ3).** Chia chuỗi mặt hàng × cửa hàng theo Syntetos–Boylan (ADI 1,32; CV² 0,49) trên các tuần trước tập chọn, chỉ tính từ tuần bán đầu tiên: đều, thất thường, thưa, thưa và thất thường. Trên CA, TX, WI, Favorita. Trong mỗi nhóm, chỉnh tham số để fill rate của chính nhóm đó đạt 85/90/95%, L = 1, 2, rồi tách đóng góp như cũ (SES + BU + số tuần bán -> XGBoost + h* + kσ, h* lấy của cả bộ). VN2 quá nhỏ nên bỏ.
   *Câu hỏi:* mô hình có còn là phần lớn nhất trong từng nhóm không; hòa giải có vượt 1% ở nhóm nào không.
2. **Lead time 3 tuần (RQ3).** CA, TX, WI, dùng dự báo 4 tuần đã lưu, cùng cách tách. Favorita và VN2 chỉ có dự báo 3 tuần nên không làm.
3. **Độ chính xác so với tồn kho (RQ1).** MASE trên tập đánh giá, trung bình h = 1..3, ở bốn cấp, của XGBoost và SES với bốn cách hòa giải. Đặt cạnh thay đổi lượng tồn ở cùng fill rate. MASE tính cùng một cách cho CA, TX, WI, Favorita.
4. **Độ vững của Favorita.** (a) Bỏ cửa hàng 29 (mở tuần 114) và 24 (nghỉ 14 tuần); (b) bỏ 10 mặt hàng bán nhiều nhất trước tập chọn. *Đạt* nếu F1 và F3 vẫn đúng.

## Sửa sau lần chạy đầu (24/12/2026)
- **MASE:** lần đầu mẫu số tính từ tuần 0, gồm cả các tuần mặt hàng chưa ra mắt, làm MASE lên khoảng 4. Sửa: tính từ tuần bán đầu tiên, cần ít nhất 13 tuần. Đối chiếu với bảng MASE đã lưu của M5. Không ảnh hưởng kết quả tồn kho.
- **Khoảng tin cậy `nan`** ở hai nhóm nhỏ của Favorita: do vài mẫu bootstrap có hai nấc fill rate trùng nhau nên không nội suy được. Bỏ các mẫu đó và ghi tỷ lệ bỏ.
- **MASE của M5:** bảng chính dùng số đã lưu ở các notebook trước (bỏ tuần không trên kệ và tuần nghi hết hàng), lấy trung bình h = 1..3. Favorita không có cờ này nên tính trên mọi tuần. Cách tính trên mọi tuần cho cả bốn bộ được giữ làm bảng phụ.
