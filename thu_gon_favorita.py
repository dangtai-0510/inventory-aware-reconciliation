"""Thu gọn dữ liệu Favorita (vài GB) thành một file zip nhỏ để gửi đi.
Cách dùng: bấm Download All trên Kaggle, giữ file favorita-grocery-sales-forecasting.zip trong thư mục Downloads (hoặc chép vào data/favorita/), rồi chạy  python thu_gon_favorita.py
Code tự giải nén. Cần trống khoảng 6 GB.
Chỉ giữ các cửa hàng ở Guayaquil, gộp theo tuần (thứ Hai đến Chủ nhật, từ 07/01/2013). Không lọc mặt hàng, không sửa số liệu.
Cần: pip install pandas numpy py7zr. Mất khoảng 5-15 phút."""
import os, sys, zipfile
import numpy as np, pandas as pd

THU_MUC = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "favorita")
THANH_PHO = "Guayaquil"; GOC = pd.Timestamp("2013-01-07"); SO_TUAN = 240      # tuần cuối đủ 7 ngày kết thúc 13/08/2017
f = lambda x: os.path.join(THU_MUC, x)
CAN = ("train.csv", "items.csv", "stores.csv", "holidays_events.csv"); os.makedirs(THU_MUC, exist_ok=True); con_thieu = lambda: [x for x in CAN if not os.path.exists(f(x))]
if con_thieu():                                    # lấy từ file zip của Kaggle, rồi giải nén từng file .7z
    noi = [THU_MUC, os.path.join(os.path.expanduser("~"), "Downloads")]; zips = [os.path.join(d, x) for d in noi if os.path.isdir(d) for x in os.listdir(d) if x.lower().startswith("favorita-grocery") and x.lower().endswith(".zip")]
    for x in con_thieu():
        if not os.path.exists(f(x + ".7z")):
            for z in zips:
                with zipfile.ZipFile(z) as k:
                    if x + ".7z" in k.namelist(): print("Lấy", x + ".7z", "từ", z, flush=True); k.extract(x + ".7z", THU_MUC); break
        if os.path.exists(f(x + ".7z")):
            try: import py7zr
            except ImportError: sys.exit("Thiếu thư viện. Chạy: pip install py7zr  rồi chạy lại.")
            print("Giải nén", x, "...", flush=True)
            with py7zr.SevenZipFile(f(x + ".7z")) as k: k.extractall(THU_MUC)
if con_thieu(): sys.exit(f"Chưa thấy {con_thieu()}. Hãy tải Download All trên Kaggle và để file zip trong Downloads hoặc {THU_MUC}.")
ch = pd.read_csv(f("stores.csv")); giu = ch.loc[ch["city"] == THANH_PHO, "store_nbr"].tolist(); print(f"{THANH_PHO}: {len(giu)} cửa hàng {giu}")
if not giu: sys.exit("Không thấy cửa hàng nào. Kiểm tra lại xem có đúng bộ dữ liệu không.")
gop, n = [], 0; RA = os.path.join("data", "favorita_thu_gon.zip"); os.makedirs("data", exist_ok=True)      # trong data/ để không lỡ đưa lên GitHub
for d in pd.read_csv(f("train.csv"), usecols=["date", "store_nbr", "item_nbr", "unit_sales", "onpromotion"], dtype={"store_nbr": "int16", "item_nbr": "int32", "unit_sales": "float32", "onpromotion": "object"}, chunksize=5_000_000):
    n += len(d); d = d[d["store_nbr"].isin(giu)]
    if len(d):
        ngay = pd.to_datetime(d["date"].astype("category").cat.categories); ma = d["date"].astype("category").cat.codes.to_numpy(); tuan = ((ngay - GOC).days // 7).to_numpy()[ma]; km = d["onpromotion"].astype(str).str.lower()
        t = pd.DataFrame({"cua_hang": d["store_nbr"].to_numpy(), "hang": d["item_nbr"].to_numpy(), "tuan": tuan, "ban": np.maximum(d["unit_sales"].to_numpy(), 0).astype("float64"), "tra_lai": np.maximum(-d["unit_sales"].to_numpy(), 0).astype("float64"), "ngay_ban": 1, "ngay_km": (km == "true").to_numpy().astype(int), "km_thieu": (km == "nan").to_numpy().astype(int)})
        gop.append(t[(t["tuan"] >= 0) & (t["tuan"] < SO_TUAN)].groupby(["hang", "cua_hang", "tuan"], as_index=False).sum())
    print(f"  đã đọc {n / 1e6:.0f} triệu dòng", flush=True)
g = pd.concat(gop).groupby(["hang", "cua_hang", "tuan"], as_index=False).sum().sort_values(["hang", "cua_hang", "tuan"])
np.savez_compressed(f("favorita_tuan.npz"), hang=g["hang"].to_numpy("int32"), cua_hang=g["cua_hang"].to_numpy("int16"), tuan=g["tuan"].to_numpy("int16"), ban=g["ban"].to_numpy("float32"), tra_lai=g["tra_lai"].to_numpy("float32"), ngay_ban=g["ngay_ban"].to_numpy("int16"), ngay_km=g["ngay_km"].to_numpy("int16"), km_thieu=g["km_thieu"].to_numpy("int16"), so_dong_goc=np.array([n]))
with zipfile.ZipFile(RA, "w", zipfile.ZIP_DEFLATED) as z:
    for x in ("favorita_tuan.npz", "items.csv", "stores.csv", "holidays_events.csv"): z.write(f(x), x)
print(f"Xong: {n:,} dòng gốc -> {len(g):,} dòng tuần, {g['hang'].nunique():,} mặt hàng. Gửi file {RA} ({os.path.getsize(RA) / 1e6:.1f} MB)")
