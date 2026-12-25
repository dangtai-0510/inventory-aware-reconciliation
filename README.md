# Dự báo nhu cầu bán lẻ hỗ trợ ra quyết định nhập hàng

Mã nguồn cho nghiên cứu ứng dụng AI trong dự báo nhu cầu sản phẩm, đánh giá bằng **kết quả tồn kho** chứ không chỉ bằng sai số dự báo.

Câu hỏi trung tâm: ở cùng một mức phục vụ (fill rate), phương án dự báo và nhập hàng nào cần giữ ít hàng hơn, và phần tiết kiệm đó đến từ đâu?

**Tác giả:** Đặng Đức Tài, TS. Nguyễn Duy Hải (Trường Đại học Phenikaa).

## Câu hỏi nghiên cứu

| | Câu hỏi | Notebook |
|---|---|---|
| RQ1 | Hòa giải phân cấp cải thiện độ chính xác và tồn kho đến đâu? | `tuan6_du_bao_tung_tuan`, `tuan7_rq1_rq3` |
| RQ2 | Chọn phương án theo chi phí tồn kho khác gì chọn theo sai số? | `tuan6_du_bao_tung_tuan`, `tuan7_cung_muc_phuc_vu` |
| RQ3 | Kiểu nhu cầu, lead time, cơ cấu chi phí và mức phục vụ ảnh hưởng thế nào? | `tuan6_rang_buoc_fill_rate`, `tuan7_tach_dong_gop`, `tuan7_rq1_rq3` |
| Độ bền | Kết luận còn đúng không khi doanh số bị hụt vì hết hàng? | `tuan7_het_hang` |
| Bổ sung | Bù nhu cầu, k riêng từng nhóm hàng, chi phí đặt hàng | `tuan7_bo_sung` |
| Quy trình | Chạy nối tiếp các bước của quy trình ra quyết định | `tuan7_quy_trinh_chuan` |
| RQ4 | Kết luận có lặp lại ở nhà bán lẻ khác không? | `tuan7_vn2`, `tuan7_favorita` |

## Kết quả chính

**1. Khi ít hết hàng, mô hình dự báo đóng góp nhiều nhất, hòa giải đóng góp rất ít** (xem điều kiện ở mục 7). Mức thay đổi lượng hàng phải giữ (%) ở cùng fill rate, khi chuyển từ SES + BU + số tuần bán sang phương án được chọn trên giai đoạn chọn. Trong ngoặc là khoảng tin cậy 95%.

| Bộ dữ liệu | Mô hình | Hòa giải | Cách đặt mức nhập | Tổng |
|---|---|---|---|---|
| M5 – CA | −8,6 [−10,4; −6,7] | −0,3 [−0,7; 0,1] | −1,2 [−2,2; −0,4] | −10,0 |
| M5 – TX | −8,1 [−10,9; −5,2] | −0,5 [−1,0; −0,2] | −3,0 [−4,1; −2,0] | −11,4 |
| M5 – WI | −11,6 [−14,1; −9,0] | −0,4 [−0,8; −0,1] | −2,2 [−3,1; −1,1] | −13,8 |
| VN2 | −32,1 [−45,3; −5,0] | +0,4 [−0,5; 0,9] | −7,4 [−12,5; −2,3] | −36,9 |
| Favorita | −14,2 [−20,0; −9,3] | 0,0 (chọn BU) | −2,8 [−6,9; −0,1] | −16,6 |

**2. Phải giữ nhiều hơn bao nhiêu hàng (%) để đạt cùng fill rate**, so với quy trình chọn gốc của nghiên cứu (20 ứng viên). Riêng Favorita chỉ chạy SES, XGBoost và LightGBM, mốc so sánh là XGBoost + BU + kσ.

| Phương pháp | CA | TX | WI | VN2 | Favorita |
|---|---|---|---|---|---|
| SES + số tuần bán | +11,2 | +13,0 | +16,1 | +58,7 | +19,9 |
| SES + kσ | +6,9 | +6,3 | +10,3 | +41,2 | +13,7 |
| AutoETS + kσ | +8,2 | +7,1 | +10,8 | +42,9* | – |
| DeepAR + kσ | +7,4 | +5,2 | +8,0 | +34,1* | – |
| XGBoost + MinT-shrink + kσ | +0,7 | +1,4 | +0,6 | +0,3* | +1,3* |
| LightGBM Tweedie + kσ | −0,7 | −0,8 | −0,8 | +3,1* | −3,8 |
| XGBoost phân vị trực tiếp | −1,9 | −0,1* | −1,1* | +5,9* | – |

\* Khoảng tin cậy 95% chứa 0.

**3. Dự báo tốt và ít hết hàng thì quy tắc đơn giản gần như đủ dùng** (xem điều kiện ở mục 7). Với SES, nhập theo số tuần bán cần thêm 4–12% hàng so với kσ. Với XGBoost, chênh lệch chỉ từ −1,7 đến +0,3% trên M5 và Favorita.

**4. Cải thiện sai số ở tầng trên ít chuyển thành tồn kho thấp hơn.** Trên M5, XGBoost + WLS giảm MASE 2,0–5,7% ở tầng nhóm hàng và tầng mặt hàng, còn lượng hàng chỉ giảm 0,9–1,3%. Trên Favorita, hòa giải không giúp giảm hàng.

**5. Chọn theo chi phí và chọn theo MASE phần lớn ra cùng một phương án.** Trên M5 – CA với b/h từ 9 trở lên, cả hai đều chọn XGBoost + WLS. Khác biệt chỉ rõ khi thiếu hàng rẻ (b/h = 1) và lead time dài hơn.

**6. Quy tắc chuyển phương án.** Chỉ đổi khi lượng hàng giảm ít nhất 1% và khoảng tin cậy không chứa 0. Bước đầu luôn là đổi SES sang XGBoost, và quy tắc giữ được ít nhất 97% lợi ích của việc thử hết các phương án.

**7. Khi doanh số khác nhu cầu thật (giả lập hết hàng 0, 5, 10, 20% số tuần).** Chọn phương án chỉ dựa trên doanh số bị hụt, chấm bằng nhu cầu thật:

- Chọn theo MASE, theo chi phí hay theo chi phí kèm fill rate đều suy giảm gần như nhau: trên M5, chi phí tăng khoảng 6%, 16% và 50%.
- Ở mức 10%, fill rate nhìn thấy là 96,0% nhưng thật ra là 92,5%.
- Mô hình vẫn giảm 8–12% lượng hàng, nhưng cách đặt mức nhập tăng từ 1–3% lên 11–15% và trở thành phần lớn nhất. Tiêu chí ghi trước "mô hình luôn đóng góp nhiều nhất" chỉ đạt 5/9 trường hợp trên M5 và 2/3 trên Favorita.
- Đã có XGBoost, nhập theo số tuần bán cần thêm 4–7% hàng so với kσ ở mức 10% và 9–13% ở mức 20% (M5, Favorita).

**8. Đối chiếu với hết hàng thật (FreshRetailNet-50K).** Trong giờ còn hàng, ngày bị hết hàng bán nhanh hơn ngày đủ hàng 22–35% sau khi kiểm soát khung giờ, loại ngày và khuyến mãi; đây là nhịp bán, không phải nhu cầu cả ngày. Chỉ chấm trên ngày đủ hàng, XGBoost sai ít hơn SES 6,1% [3,8; 8,4].

**9. Bốn phân tích bổ sung** (`tuan7_bo_sung`, trên M5, làm sau khi đã xem kết quả mục 7).

- **Ghi lại lúc hết hàng và bù nhu cầu:** coi doanh số tuần hết hàng là mức nhu cầu tối thiểu rồi bù bằng kỳ vọng có điều kiện thì lấy lại 60% (mức 10%) và 66% (mức 20%) phần chi phí tăng thêm. Bù bằng trung bình 8 tuần trước chỉ lấy lại 8–10%. Sau khi bù đúng cách, mô hình lại đóng góp lớn nhất ở 6/6 trường hợp, không bù là 2/6.
- **LightGBM khi có hết hàng** cần ít hơn XGBoost 0,3–0,4% hàng, không đổi kết luận.
- **k riêng cho từng nhóm hàng:** ở yêu cầu 85%, nhóm thấp nhất tăng từ 74–75% lên 84–85%, tốn thêm 2,3% hàng [1,6; 3,0] tính chung các mức yêu cầu.
- **Chi phí đặt hàng:** XGBoost đặt nhiều hơn SES 1–7% số lần. Khi mỗi lần đặt đắt bằng giữ 20 đơn vị trong một tuần, lợi thế gần như hết trên M5, nên tiêu chí ghi trước không đạt.

**10. Chạy trọn quy trình** (`tuan7_quy_trinh_chuan`, trên M5). So với SES + BU + số tuần bán, quy trình cần ít hàng hơn 12, 19 và 23% ở cùng fill rate thật khi 0, 10 và 20% số tuần bị hụt. Đây là kiểm tra tính nhất quán, vì các bước được rút ra một phần từ chính M5. Fill rate vẫn thiếu 1,9 và 4,3 điểm so với yêu cầu khi có hết hàng, nên mục tiêu cần cộng thêm phần dự phòng.

### Những điều nghiên cứu không khẳng định

- Không rẻ hơn mọi phương pháp: LightGBM cần ít hàng hơn trên M5 và Favorita.
- Không kết luận hòa giải vô ích: với XGBoost, nó giảm khoảng 1% hàng trên M5, và vẫn cần khi số liệu các cấp phải khớp nhau.
- Kết quả VN2 có khoảng tin cậy rất rộng, một số kiểm định độ vững không đạt trên bộ này.

## Phương pháp

- **Cây phân cấp**, riêng cho từng nhóm hàng: nhóm hàng → nhóm hàng × cửa hàng → mặt hàng → mặt hàng × cửa hàng (tầng đặt hàng). VN2 dùng toàn chuỗi → ngành hàng → sản phẩm → sản phẩm × cửa hàng.
- **Mô hình trên M5 và VN2:** MA 4 tuần, SES, AutoETS (TSB cho mặt hàng bán thưa), XGBoost, DeepAR. Đối chứng thêm: LightGBM Tweedie, XGBoost phân vị.
- **Hòa giải:** BU, MinT-OLS, MinT-WLS, MinT-shrink.
- **Dự báo:** riêng từng tuần h = 1..L + R rồi cộng lại; mọi đặc trưng chỉ dùng thông tin có tại lúc đặt hàng, đã thử rò rỉ bằng cách xáo trộn tương lai.
- **Tồn kho:** chính sách (R,S), xét lại mỗi tuần (R = 1), thiếu hàng thì mất doanh số. Mức đích S đặt theo một trong ba cách: dự báo + kσ, số tuần bán (c × dự báo), hoặc phân vị trực tiếp.
- **Kịch bản:** lead time L = 1, 2 tuần (thử thêm 3 tuần trên M5, VN2 dùng 2); b/h = 9, 19, 99, thêm b/h = 1 để đối chiếu và b/h = 5 cho VN2; fill rate 85%, 90%, 95%.
- **So sánh công bằng:** chỉnh mọi phương pháp về đúng cùng fill rate trên giai đoạn đánh giá rồi so lượng hàng. Khoảng tin cậy lấy từ bootstrap ghép cặp 5.000 lần theo cụm mặt hàng và khối 4 tuần.
- **Tách phần đóng góp:** tính đủ 8 tổ hợp (mô hình, hòa giải, cách đặt mức nhập) rồi lấy trung bình trên 6 thứ tự (giá trị Shapley).

## Dữ liệu

| Bộ | Phạm vi dùng | Giai đoạn chọn | Giai đoạn đánh giá | Vai trò |
|---|---|---|---|---|
| M5 – CA | 4 cửa hàng, 12.196 chuỗi | tuần 177–228 | tuần 229–280 | phát triển phương pháp |
| M5 – TX, WI | 3 cửa hàng, 9.147 chuỗi mỗi bang | tuần 177–228 | tuần 229–280 | thử lại giả thuyết |
| VN2 | 599 chuỗi | tuần 61–112 | tuần 113–164 | nhà bán lẻ thứ hai |
| Favorita | 8 cửa hàng Guayaquil, 17.523 chuỗi | tuần 136–187 | tuần 188–239 | kiểm chứng một lần, giả thuyết ghi trước khi có dữ liệu |

Dữ liệu không có trong kho này. Tải từ trang gốc rồi đặt vào `data/`:

1. **M5** ([Kaggle](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data)): đặt `sales_train_evaluation.csv`, `calendar.csv`, `sell_prices.csv` vào `data/m5/`. Cần thêm `sales_test_evaluation.csv` (28 ngày cuối), có trong [m5.zip của Nixtla](https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip).
2. **VN2** ([SupChains/VN2](https://github.com/SupChains/VN2)): đặt các file Master, In Stock, Initial State, Sales (tuần 0–8) và Submission Template vào `data/vn2/`.
3. **Favorita** ([Kaggle](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data)): bấm Download All, để file zip trong thư mục Downloads hoặc `data/favorita/`, rồi chạy `python thu_gon_favorita.py`. Cần trống khoảng 6 GB.
4. **FreshRetailNet-50K** ([Hugging Face](https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K), giấy phép CC BY 4.0): đặt `train.parquet` và `eval.parquet` vào `data/freshretail/`, rồi chạy `python tuan7_freshretail.py A`, `A2`, `B`.
5. **Store Item Demand** ([Kaggle](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data)), chỉ dùng ở tuần 1: đặt `train.csv` vào `data/kaggle_store_item/`.

## Chạy lại

```
pip install -r requirements.txt
jupyter notebook
```

Kết quả hiện tại của nghiên cứu nằm ở các notebook tuần 6 và 7. Chạy theo đúng thứ tự sau, vì notebook sau đọc file do notebook trước tạo ra. Thời gian tính cho lần chạy đầu trên CPU 2 nhân; các lần sau chỉ mất vài phút vì dự báo đã lưu trong `data/`.

| Thứ tự | Notebook | Nội dung | Lần đầu |
|---|---|---|---|
| 1 | `tuan6_du_bao_tung_tuan` | dự báo từng tuần và mô phỏng trên CA | 70–80 phút |
| 2 | `tuan6_rang_buoc_fill_rate` | chọn phương án khi có yêu cầu fill rate tối thiểu | 3 phút |
| 3 | `tuan7_cung_muc_phuc_vu` | so với 7 phương pháp hiện có ở cùng fill rate | 45 phút |
| 4 | `tuan7_vn2` | kiểm tra khái quát trên VN2 | 35 phút |
| 5 | `tuan7_tach_dong_gop` | tách phần đóng góp, thử lại trên TX và WI | khoảng 1 giờ mỗi bang |
| 6 | `tuan7_kiem_dinh` | bảy kiểm định độ vững | 30–50 phút mỗi bang |
| 7 | `tuan7_quy_tac_chuyen` | quy tắc chuyển phương án | vài phút |
| 8 | `tuan7_favorita` | kiểm chứng trên Favorita | 30–60 phút |
| 9 | `tuan7_rq1_rq3` | độ chính xác so với tồn kho, kiểu nhu cầu, lead time 3 tuần | khoảng 10 phút |
| 10 | `tuan7_het_hang` | giả lập hết hàng, so ba cách chọn phương án | khoảng 2,5 giờ, cần 8 GB RAM trống |
| 11 | `tuan7_bo_sung` | bù nhu cầu, LightGBM, k riêng, chi phí đặt hàng | khoảng 2,5 giờ, cần 8 GB RAM trống |
| 12 | `tuan7_quy_trinh_chuan` | chạy trọn quy trình ra quyết định | vài phút, sau khi đã chạy bước 11 |

Các notebook tuần 1–5 là giai đoạn khám phá, giữ lại để theo dõi quá trình. Con số chi phí ở tuần 4–5 **đã được thay** bằng kết quả tuần 6, sau khi sửa rò rỉ giá và đổi sang dự báo riêng từng tuần.

## Cấu trúc thư mục

```
tuan1_eda_m5_kaggle.ipynb            # khám phá dữ liệu M5 và Store Item
tuan2_3_autoets.ipynb                # mô hình nền, hòa giải, mô phỏng tồn kho; thử DeepAR và LSTM
tuan4_hoa_giai_lai_ngoai_mau.ipynb   # trước và sau hòa giải, bias, mô hình lai
tuan5_kiem_chung.ipynb               # kiểm toán dữ liệu, giao thức chọn, bootstrap
tuan6_*.ipynb, tuan7_*.ipynb         # xem bảng "Chạy lại"

tuan7_du_bao_doi_chung.py            # học LightGBM và XGBoost phân vị trên CA
tuan7_du_bao_bang.py                 # dự báo cho TX và WI
tuan7_kiem_dinh_xgb.py               # XGBoost 5 seed và 2 biến thể bỏ bớt biến
tuan7_favorita_du_bao.py             # dự báo và hòa giải cho Favorita
tuan7_het_hang.py                    # tạo doanh số bị hụt và học lại dự báo trên M5
tuan7_het_hang_bo_sung.py            # như trên cho Favorita và VN2
tuan7_het_hang_xu_ly.py              # bù doanh số các tuần hết hàng rồi học lại; LightGBM khi có hết hàng
tuan7_freshretail.py                 # đối chiếu với hết hàng thật ở FreshRetailNet-50K
thu_gon_favorita.py                  # thu gọn dữ liệu Favorita tải từ Kaggle
vn2_simulate.py, vn2_benchmark.py    # bộ mô phỏng và đối chứng chính thức của VN2

tuan7_khoa_*.md                      # cách làm, giả thuyết và tiêu chí ghi trước khi chạy
requirements.txt
LICENSE-VN2-simulator.txt            # giấy phép MIT của bộ mô phỏng VN2
data/                                # dữ liệu, dự báo và bảng kết quả (không đưa lên GitHub)
```

Các file `.py` dự báo ở trên (trừ `tuan7_freshretail.py`) được notebook tự gọi khi chưa có dự báo.

## Hạn chế

- Doanh số được coi là nhu cầu; khi hết hàng, nhu cầu thật có thể cao hơn. Favorita không có cờ hết hàng và không có giá.
- So sánh ở cùng fill rate là hồi cứu. Khi khóa tham số trên giai đoạn chọn, fill rate thực tế trên Favorita có trường hợp thấp hơn yêu cầu 1,46 điểm.
- Hết hàng ở mục 7 và 9 là giả lập. Phần bù nhu cầu giả định biết chính xác tuần nào kho về 0.
- M5 và VN2 đã được xem nhiều lần khi phát triển phương pháp; chỉ Favorita là dữ liệu chưa xem.
- Ngoài mục 9, hệ số k dùng chung cho mọi mặt hàng trong một kịch bản. Chi phí đặt hàng mới kiểm tra độ nhạy, chính sách chưa được tối ưu theo nó.

## Trạng thái

Phần thực nghiệm đã xong. Bản thảo đang được viết.

## Ghi nhận

`vn2_simulate.py` và `vn2_benchmark.py` thuộc SupChains, giấy phép MIT (xem `LICENSE-VN2-simulator.txt`). Dữ liệu thuộc về các đơn vị cung cấp và tuân theo điều lệ của từng cuộc thi.
