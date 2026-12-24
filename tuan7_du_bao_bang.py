"""Tuần 7: dự báo cho một bang của M5 (TX, WI hoặc CA), cùng mô hình, tham số, mốc học và cách chống rò rỉ như CA.
Cách chạy: python tuan7_du_bao_bang.py TX   (khoảng 1 giờ trên CPU 2 nhân). Lưu data/tam_du_bao_tuan7_<bang>.npz và data/tam_doi_chung_tuan7_<bang>.npz.
Notebook tuan7_tach_dong_gop.ipynb tự gọi file này khi chưa có dự báo."""
import matplotlib; matplotlib.use("Agg")
import sys, os, json, time, warnings, logging
import numpy as np, pandas as pd, matplotlib.pyplot as plt, numba as nb, xgboost as xgb
warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
BANG = sys.argv[1]; CH = {"CA": 4, "TX": 3, "WI": 3}[BANG]; SNAP = {"CA": range(1, 11), "TX": (1, 3, 5, 6, 7, 9, 11, 12, 13, 15), "WI": (2, 3, 5, 6, 8, 9, 11, 12, 14, 15)}[BANG]      # số cửa hàng và ngày phát SNAP của từng bang
DIR = os.path.join("data", "m5"); FILE_DB = os.path.join("data", f"tam_du_bao_tuan7_{BANG}.npz"); FILE_DA = os.path.join("data", f"tam_deepar_tuan7_{BANG}.npz")
H = 4                                              # dự báo tối đa 4 tuần: đủ cho L = 3, R = 1
T0, T_A, T_TR, T_TE = 141, 141, 177, 229           # mốc học: tới tuần 140, 176, 228
MOC = [(T_A, 141, 177), (T_TR, 177, 229), (T_TE, 229, 281)]    # (học tới trước tuần, dự báo cho các tuần đặt hàng từ, tới trước)
MH = ["MA4", "SES", "AutoETS", "XGBoost", "DeepAR"]; CACH = ["BU", "OLS", "WLS", "MinT-shrink"]
TANG = ["Nhóm hàng", "Nhóm hàng × cửa hàng", "Mặt hàng", "Mặt hàng × cửa hàng"]
cal = pd.read_csv(os.path.join(DIR, "calendar.csv"), parse_dates=["date"]); cal["d"] = [f"d_{i + 1}" for i in range(len(cal))]
a = pd.read_csv(os.path.join(DIR, "sales_train_evaluation.csv")); a = a[a["state_id"] == BANG]
b = pd.read_csv(os.path.join(DIR, "sales_test_evaluation.csv")); a = a.merge(b[["item_id", "store_id"] + [c for c in b if c.startswith("d_")]], on=["item_id", "store_id"], how="left")
ngay_c = [c for c in a if c.startswith("d_")]; wk = cal.set_index("d").loc[ngay_c, "wm_yr_wk"].to_numpy(); tuan, vt = np.unique(wk, return_inverse=True)
X = a[ngay_c].to_numpy(np.float32); Y = np.stack([X[:, vt == j].sum(1) for j in range(len(tuan))], 1); du = np.bincount(vt) == 7
Y, tuan = Y[:, du].astype(float), tuan[du]; info = a[["item_id", "dept_id", "store_id"]].reset_index(drop=True); del X, a, b; N, W = Y.shape
sp = pd.read_csv(os.path.join(DIR, "sell_prices.csv")); sp = sp[sp["store_id"].str.startswith(BANG) & sp["wm_yr_wk"].isin(tuan)]
GIA = np.full((N, W), np.nan)
GIA[pd.Series(np.arange(N), index=info["store_id"] + "|" + info["item_id"]).loc[(sp["store_id"] + "|" + sp["item_id"]).to_numpy()].to_numpy(), pd.Series(np.arange(W), index=tuan).loc[sp["wm_yr_wk"].to_numpy()].to_numpy()] = sp["sell_price"].to_numpy(); del sp
KE = ~np.isnan(GIA)                                # trên kệ = có giá trong tuần

@nb.njit
def nghi_het_hang(y, ok, tai_cho, dai=4, muc=2.0, cua=8):
    """>= 4 tuần 0 liền sau khi đang bán >= 2/tuần. tai_cho=True: chỉ đánh dấu từ tuần thứ 4, lúc đã biết được."""
    n = len(y); f = np.zeros(n, np.bool_); t = 0
    while t < n:
        if ok[t] and y[t] == 0:
            s = t
            while t < n and ok[t] and y[t] == 0: t += 1
            v = 0.0; m = 0
            for u in range(max(0, s - cua), s):
                if ok[u]: v += y[u]; m += 1
            if t - s >= dai and m >= 4 and v / m >= muc: f[(s + dai - 1 if tai_cho else s):t] = True
        else: t += 1
    return f
co = lambda T, tai_cho=False: np.stack([nghi_het_hang(Y[i, :T], KE[i, :T], tai_cho) for i in range(N)])
OK_SAU = KE & ~co(W)                               # nhìn cả đoạn: CHỈ dùng để chấm điểm MASE
OK_CHO = KE & ~co(W, True)                         # biết tại chỗ: dùng khi cập nhật dự báo
OK_HOC = {T: KE[:, :T] & ~co(T) for T in (T_A, T_TR, T_TE)}      # dùng khi học: chỉ nhìn tới mốc học
# Lịch: sự kiện và SNAP đã công bố trước nên được dùng cho tuần tương lai. File lịch hết ở tuần 281 nên nối thêm 3 tuần (18/6 – 8/7/2016)
c2 = cal.copy(); c2["w"] = (c2["date"] - cal["date"].iloc[0]).dt.days // 7
them = pd.DataFrame({"date": pd.date_range(cal["date"].iloc[-1] + pd.Timedelta(days=1), periods=(W + H - 1) * 7 - len(cal))}); them["w"] = (them["date"] - cal["date"].iloc[0]).dt.days // 7; them[f"snap_{BANG}"] = them["date"].dt.day.isin(SNAP).astype(int)
for ngay, loai in {"2016-07-04": "National", "2016-07-06": "Religious"}.items(): them.loc[them["date"] == ngay, ["event_name_1", "event_type_1"]] = [ngay, loai]
c2 = pd.concat([c2, them], ignore_index=True); c2["su_kien"] = c2["event_name_1"].notna().astype(int) + c2["event_name_2"].notna().astype(int)
for ten, loai in {"the_thao": "Sporting", "van_hoa": "Cultural", "quoc_le": "National", "ton_giao": "Religious"}.items(): c2[ten] = (c2["event_type_1"] == loai).astype(int) + (c2["event_type_2"] == loai).astype(int)
LICH = c2.groupby("w").agg(su_kien=("su_kien", "sum"), the_thao=("the_thao", "sum"), van_hoa=("van_hoa", "sum"), quoc_le=("quoc_le", "sum"), ton_giao=("ton_giao", "sum"), snap=(f"snap_{BANG}", "sum"), ngay=("date", "min"))
LICH["su_kien_tuan_sau"] = np.r_[LICH["su_kien"].to_numpy()[1:], 0]; tn = LICH["ngay"].dt.isocalendar().week.to_numpy().astype(float); LICH["woy_sin"], LICH["woy_cos"] = np.sin(2 * np.pi * tn / 52.18), np.cos(2 * np.pi * tn / 52.18); LICH["thang"] = LICH["ngay"].dt.month
TUAN_NAM = np.minimum(tn.astype(int), 52) - 1; assert len(LICH) == W + H - 1
print(f"{N} chuỗi × {W} tuần; cờ hết hàng biết tại chỗ {100 * (KE & ~OK_CHO).mean():.1f}%, nhìn cả đoạn {100 * (KE & ~OK_SAU).mean():.1f}%")
def truot(A, k):                                   # trung bình k tuần trước tuần t
    c = np.cumsum(np.c_[np.zeros(len(A)), A], 1); B = np.full(A.shape, np.nan); B[:, k:] = (c[:, k:-1] - c[:, :-k - 1]) / k; return B
def lui(A, k): B = np.full(A.shape, np.nan); B[:, k:] = A[:, :-k]; return B
def gia_nhan_qua(Y, GIA):
    """Giá tại tuần t so với trung vị giá từ đầu tới t; mức giảm so với giá cao nhất 8 tuần; trọng số = doanh số 52 tuần trước t."""
    g = pd.DataFrame(GIA.T); tv = g.expanding(min_periods=1).median().to_numpy().T; mx = g.rolling(8, min_periods=1).max().to_numpy().T
    c = np.cumsum(np.c_[np.zeros(len(Y)), Y], 1); tt = np.arange(Y.shape[1]); return np.nan_to_num(GIA / tv, nan=1.0), np.nan_to_num(1 - GIA / mx, nan=0.0), c[:, tt] - c[:, np.maximum(tt - 52, 0)] + 1e-3
def dung_cay(Y, GIA):
    KE = ~np.isnan(GIA); G, GG, TS = gia_nhan_qua(Y, GIA); cay = []
    for d in np.unique(info["dept_id"]):
        r = np.where(info["dept_id"] == d)[0]; r = r[np.lexsort((info.loc[r, "store_id"], info.loc[r, "item_id"]))]; it, st = info.loc[r, "item_id"].to_numpy(), info.loc[r, "store_id"].to_numpy(); its = np.unique(it); m, ni = len(r), len(its)
        S = np.vstack([np.ones((1, m)), (st[None] == np.array([f"{BANG}_{i}" for i in range(1, CH + 1)])[:, None]), (it[None] == its[:, None]), np.eye(m)]).astype(float); on = KE[r].astype(float); w = TS[r]; mau = S @ (w * on); co_ = mau > 0
        cay.append(dict(dept=d, rows=r, S=S, nb=m, ni=ni, tang=np.repeat([0, 1, 2, 3], [1, CH, ni, m]), Y=S @ Y[r], KE=S @ on > 0,
                        gia=np.where(co_, S @ (w * on * G[r]) / np.maximum(mau, 1e-9), 1.0), giam=np.where(co_, S @ (w * on * GG[r]) / np.maximum(mau, 1e-9), 0.0), ke=mau / (S @ w)))
    return cay
def ok_nut(c, M):                                  # cờ dùng được của từng nút: 2 tầng trên luôn dùng, mặt hàng cần có trên kệ, tầng đáy theo M
    T = M.shape[1]; k = c["KE"][:, :T].copy(); k[:1 + CH] = True; k[-c["nb"]:] = M[c["rows"]]; return k
CAY = dung_cay(Y, GIA); print(f"{len(CAY)} cây, {sum(len(c['S']) for c in CAY)} nút, tầng đáy {sum(c['nb'] for c in CAY)} chuỗi")
from statsforecast.models import AutoETS
def db_ma4(Yn): return truot(Yn, 4)
def db_ses(Yn, T, luoi=(0.05, 0.1, 0.2, 0.3, 0.5)):
    Fs = np.full((len(luoi),) + Yn.shape, np.nan)
    for j, al in enumerate(luoi):
        l = Yn[:, :4].mean(1)
        for t in range(1, W): l = al * Yn[:, t - 1] + (1 - al) * l if t > 1 else l; Fs[j, :, t] = l
    return Fs[np.nanmean((Fs[:, :, 52:T] - Yn[None, :, 52:T]) ** 2, 2).argmin(0), np.arange(len(Yn))]
def loai_cau(y, ok):
    y = y[ok]; z = y[y > 0]
    if len(z) < 2: return "Thưa"
    return "Thưa" if len(y) / len(z) >= 1.32 else "Đều"
def db_tsb(Yn, OKn, T, luoi=(0.05, 0.1, 0.2, 0.3)):  # OKn: cờ biết tại chỗ
    y0 = np.where(OKn[:, :26], Yn[:, :26], np.nan); z0 = np.nan_to_num(np.nanmean(np.where(y0 > 0, y0, np.nan), 1), nan=1.0); p0 = np.where(np.isnan(y0).all(1), 0.1, np.nanmean(np.where(np.isnan(y0), np.nan, y0 > 0), 1)); tot, sm = None, None
    for ad in luoi:
        for ap in luoi:
            z, p, F = z0.copy(), p0.copy(), np.zeros(Yn.shape)
            for t in range(W):
                F[:, t] = p * z; ok = OKn[:, t]; ban = ok & (Yn[:, t] > 0); z = np.where(ban, z + ad * (Yn[:, t] - z), z); p = np.where(ok, p + ap * (ban - p), p)
            e = np.nanmean(np.where(OKn[:, 52:T], (F[:, 52:T] - Yn[:, 52:T]) ** 2, np.nan), 1); e = np.nan_to_num(e, nan=np.inf)
            if tot is None: tot, sm = F, e
            else: h = e < sm; tot[h] = F[h]; sm = np.where(h, e, sm)
    return tot
def mua_vu(y):
    k = np.r_[0.5, np.ones(51), 0.5] / 52; cma = np.full(len(y), np.nan); cma[26:len(y) - 26] = np.convolve(y, k, "valid"); de = y - cma; tn = TUAN_NAM[:len(y)]
    S = np.array([np.nanmean(de[tn == w]) if np.any(~np.isnan(de[tn == w])) else 0.0 for w in range(52)]); S = np.nan_to_num(S - np.nanmean(S)); con = de - S[tn]; v = ~np.isnan(de)
    return S, (max(0.0, 1 - np.var(con[v]) / max(np.var(de[v]), 1e-12)) if v.sum() > 52 else 0.0)
def db_autoets(c, T, a, b):                        # trả về H × nút × tuần đặt hàng trong [a, b)
    Yn, OKn = c["Y"], ok_nut(c, OK_CHO); R = np.zeros((H, len(Yn), b - a)); day = c["tang"] == 3
    thua = day & np.array([loai_cau(Yn[i, :T_A], OKn[i, :T_A]) == "Thưa" for i in range(len(Yn))]); R[:, thua] = db_tsb(Yn[thua], OKn[thua], T)[None, :, a:b]
    for i in np.where(~thua)[0]:
        y = Yn[i]; nz = np.nonzero(y[:T])[0]
        if len(nz) == 0: continue
        b0 = nz[0]; mv = np.zeros(W + H - 1)
        if c["tang"][i] <= 1 and T - b0 >= 104:
            S, dm = mua_vu(y[:T][b0:] if b0 == 0 else y[b0:T])
            if dm > 0.4: mv = S[TUAN_NAM]
        z = y - mv[:W]
        try:
            m = AutoETS(model="ZZN" if c["tang"][i] <= 1 else "ZNN").fit(z[b0:T])
            if c["tang"][i] <= 1:                  # có thể có xu hướng và mùa vụ: dự báo riêng từng bước
                for t in range(a, b): R[:, i, t - a] = m.forward(y=z[b0:t], h=H)["mean"] + mv[t:t + H]
            else: R[:, i] = np.r_[np.zeros(b0), m.forward(y=z[b0:], h=1, fitted=True)["fitted"]][None, a:b]      # không xu hướng: mọi bước bằng nhau
        except Exception: R[:, i] = pd.Series(y).shift(1).rolling(8, min_periods=1).mean().fillna(0).to_numpy()[None, a:b]
    return np.clip(R, 0, None)
if not os.path.exists(FILE_DB):
    t0 = time.time()
    for c in CAY:                                  # F[mô hình]: H × nút × 140 tuần đặt hàng (141–280); F[h-1, i, t-T0] là dự báo cho tuần t+h-1, lập đầu tuần t
        c["F"] = {"MA4": np.repeat(db_ma4(c["Y"])[None, :, T0:], H, 0), "SES": np.concatenate([np.repeat(db_ses(c["Y"], T)[None, :, a:b], H, 0) for T, a, b in MOC], 2), "AutoETS": np.concatenate([db_autoets(c, *m) for m in MOC], 2)}
        print(f"{c['dept']:12s} MA4, SES, AutoETS xong ({time.time() - t0:.0f} s)", flush=True)
COT_LICH = ["su_kien", "the_thao", "van_hoa", "quoc_le", "ton_giao", "snap", "su_kien_tuan_sau", "woy_sin", "woy_cos", "thang"]; ML = LICH[COT_LICH].to_numpy(np.float32)
def bien_goc(c, j):                                # đặc trưng tại đầu tuần t: doanh số tới t-1, giá và trạng thái trên kệ của tuần t
    Yn = c["Y"]; tb13 = truot(Yn, 13); tong = np.cumsum(Yn, 1) / np.arange(1, Yn.shape[1] + 1); tb0 = lui(tong, 1)
    day = c["tang"] == 3; nen = np.nan_to_num(np.nanmedian(np.where(c["KE"][day] & (np.nan_to_num(tb13[day]) > 0), tb13[day], np.nan), 0), nan=1.0)     # chuỗi chưa có doanh số: mượn mức của hàng cùng nhóm
    s = np.where(np.nan_to_num(tb13) > 0, tb13, np.where(np.nan_to_num(tb0) > 0, tb0, nen[None])); m8 = truot(Yn, 8)
    F = [x / s for x in [lui(Yn, 1), lui(Yn, 2), lui(Yn, 3), lui(Yn, 4), truot(Yn, 4), m8, tb13, truot(Yn, 26), np.sqrt(np.maximum(truot(Yn ** 2, 8) - m8 ** 2, 0))]]
    F += [truot((Yn == 0).astype(float), 8), c["gia"], c["giam"], c["gia"] / np.maximum(lui(c["gia"], 1), 1e-6), c["ke"], np.broadcast_to(c["tang"][:, None], Yn.shape), np.full(Yn.shape, j), np.log(s)]
    return np.stack(F, -1).astype(np.float32), s
def bien_h(c, B, s, h, a, b):                      # thêm thông tin của tuần đích t+h-1: doanh số cùng tuần năm trước và lịch (đều đã biết ở tuần t)
    t = np.arange(a, b); return np.concatenate([B[:, a:b], (c["Y"][:, t + h - 1 - 52] / s[:, a:b])[..., None].astype(np.float32), np.broadcast_to(ML[t + h - 1][None], (len(B), b - a, ML.shape[1]))], -1)
TS_XGB = dict(n_estimators=500, learning_rate=0.05, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0)      # giữ nguyên tham số tuần 4
if not os.path.exists(FILE_DB):
    GOC = [bien_goc(c, j) for j, c in enumerate(CAY)]
    for c in CAY: c["F"]["XGBoost"] = np.zeros((H, len(c["Y"]), W - T0))
    for T, a, b in MOC:
        t0 = time.time()
        for h in range(1, H + 1):                  # mỗi h một mô hình; chỉ học các cặp có tuần đích trước mốc T
            Xs, ys = [], []
            for c, (B, s) in zip(CAY, GOC):
                e = T - h + 1; k = (ok_nut(c, OK_HOC[T])[:, 52 + h - 1:T] & ok_nut(c, KE)[:, 52:e]).ravel(); Xs.append(bien_h(c, B, s, h, 52, e).reshape(-1, B.shape[-1] + 1 + ML.shape[1])[k]); ys.append(np.clip(c["Y"][:, 52 + h - 1:T] / s[:, 52:e], 0, 20).ravel()[k].astype(np.float32))
            Xs, ys = np.concatenate(Xs), np.concatenate(ys); mo = xgb.XGBRegressor(**TS_XGB).fit(Xs, ys); del Xs, ys
            for c, (B, s) in zip(CAY, GOC): c["F"]["XGBoost"][h - 1][:, a - T0:b - T0] = np.clip(mo.predict(bien_h(c, B, s, h, a, b).reshape(-1, B.shape[-1] + 1 + ML.shape[1])).reshape(len(B), -1), 0, None) * s[:, a:b]
        print(f"XGBoost học tới tuần {T - 1}, {H} mô hình cho h = 1..{H}: {time.time() - t0:.0f} s", flush=True)
# Phép thử rò rỉ: xáo trộn mọi doanh số từ tuần t và mọi giá sau tuần t, rồi kiểm tra đặc trưng và dự báo tại tuần t có đổi không
rng = np.random.default_rng(0); KQ = {}
for t in (150, 200, 250):
    Y2, G2 = Y.copy(), GIA.copy(); Y2[:, t:] = rng.integers(0, 500, Y2[:, t:].shape); G2[:, t + 1:] = np.where(rng.random(G2[:, t + 1:].shape) < 0.3, np.nan, rng.uniform(1, 99, G2[:, t + 1:].shape)); KE2 = ~np.isnan(G2)
    OK2 = KE2 & ~np.stack([nghi_het_hang(Y2[i], KE2[i], True) for i in range(N)]); d_xgb = d_tk = 0.0
    for j, (c, c_) in enumerate(zip(CAY, dung_cay(Y2, G2))):
        A, s = bien_goc(c, j); B, s_ = bien_goc(c_, j); d_xgb = max(d_xgb, np.nanmax(np.abs(A[:, t] - B[:, t])), np.nanmax(np.abs(s[:, t] - s_[:, t]) / s[:, t])); T = max(m[0] for m in MOC if m[0] <= t); day = c["tang"] == 3
        for x, y in [(db_ma4(c["Y"]), db_ma4(c_["Y"])), (db_ses(c["Y"], T), db_ses(c_["Y"], T)), (db_tsb(c["Y"][day], OK_CHO[c["rows"]], T), db_tsb(c_["Y"][day], OK2[c["rows"]], T))]: d_tk = max(d_tk, np.nanmax(np.abs(x[:, t] - y[:, t])))
    KQ[f"Tuần {t}"] = {"Đặc trưng XGBoost, giá, trên kệ": d_xgb, "Dự báo MA4, SES, TSB": d_tk}
KQ = pd.DataFrame(KQ).T; assert (KQ < 1e-6).all().all(); print("Sai khác lớn nhất sau khi xáo trộn tương lai (phải bằng 0):"); KQ
if not os.path.exists(FILE_DB):
    for x in ["pytorch_lightning", "lightning", "lightning.pytorch"]: logging.getLogger(x).setLevel(logging.ERROR)
    dau = np.cumsum([0] + [len(c["Y"]) for c in CAY]); NN = dau[-1]
    if os.path.exists(FILE_DA): FD_ = np.load(FILE_DA)["F"]; print("Đọc DeepAR từ", FILE_DA)
    else:
        from neuralforecast import NeuralForecast
        from neuralforecast.models import DeepAR
        ds = pd.date_range("2011-01-29", periods=W + H, freq="W-SAT").to_numpy(); Yall = np.vstack([c["Y"] for c in CAY]).astype(np.float32); G3 = {k: np.vstack([c[k] for c in CAY]).astype(np.float32) for k in ["gia", "giam", "ke"]}; CL_ = ["su_kien", "snap", "su_kien_tuan_sau", "woy_sin", "woy_cos"]; ML5 = LICH[CL_].to_numpy(np.float32)
        def bang(uid, y, g, tu):                   # y, g: khối × tuần; tu: tuần đầu của từng khối
            n, m = uid.size, next(iter(g.values())).shape[1]; w = (tu[:, None] + np.arange(m)).ravel(); D = {"unique_id": np.repeat(uid, m), "ds": ds[w]}
            if y is not None: D["y"] = y.ravel()
            return pd.DataFrame(D | {k: v.ravel() for k, v in g.items()} | {k: ML5[w, q] for q, k in enumerate(CL_)})
        FD_ = np.zeros((H, NN, W - T0), np.float32)
        for T, a, b in MOC:
            t0 = time.time(); mo = DeepAR(h=H, input_size=52, futr_exog_list=["gia", "giam", "ke"] + CL_, max_steps=500, batch_size=128, scaler_type="robust", enable_progress_bar=False, enable_model_summary=False, random_seed=0, num_lr_decays=3, trajectory_samples=30, logger=False, enable_checkpointing=False)      # giữ nguyên cấu hình tuần 4
            nf = NeuralForecast(models=[mo], freq="W-SAT"); nf.fit(bang(np.arange(NN), Yall[:, :T], {k: v[:, :T] for k, v in G3.items()}, np.zeros(NN, int))); t1 = time.time()
            for o in np.array_split(np.arange(a, b), int(np.ceil((b - a) / 4))):          # mỗi (nút, tuần đặt hàng) là một chuỗi 52 tuần
                tu = np.repeat(o, NN); uid = np.arange(len(tu)); ls = lambda A: np.concatenate([A[:, t - 52:t] for t in o])
                gt = {k: np.concatenate([np.repeat(v[:, t:t + 1], H, 1) for t in o]) for k, v in G3.items()}          # giá H tuần tới = giá lúc đặt hàng, không dùng giá tương lai
                p = nf.predict(df=bang(uid, ls(Yall), {k: ls(v) for k, v in G3.items()}, tu - 52), futr_df=bang(uid, None, gt, tu)).sort_values(["unique_id", "ds"])["DeepAR"].to_numpy(np.float32).reshape(len(o), NN, H)
                for q, t in enumerate(o): FD_[:, :, t - T0] = np.clip(p[q].T, 0, None)
            print(f"DeepAR học tới tuần {T - 1}: học {t1 - t0:.0f} s, dự báo {b - a} tuần đặt hàng {time.time() - t1:.0f} s", flush=True)
        np.savez_compressed(FILE_DA, F=FD_)
    for j, c in enumerate(CAY): c["F"]["DeepAR"] = FD_[:, dau[j]:dau[j + 1]].astype(float)
SD_SAN = 0.5
def W_shrink(E):
    E = E - E.mean(1, keepdims=True); T = E.shape[1]; sd = np.maximum(E.std(1, ddof=1), SD_SAN); Z = E / sd[:, None]; R = Z @ Z.T / (T - 1); w2 = (Z ** 2) @ (Z ** 2).T
    v = T / (T - 1) ** 3 * (w2 - T * (R * (T - 1) / T) ** 2); off = ~np.eye(len(E), dtype=bool); lam = np.clip(v[off].sum() / (R[off] ** 2).sum(), 0, 1); return (lam * np.eye(len(E)) + (1 - lam) * R) * np.outer(sd, sd)
def ma_tran_P(S, m, Wm):                           # P = J - J W C' (C W C')^-1 C với C = [I, -A]: tương đương (S'W^-1 S)^-1 S'W^-1 nhưng chỉ giải hệ cỡ số nút tổng
    n = len(S); a = n - m; A = S[:a]; C = np.c_[np.eye(a), -A]; CW = Wm[:a] - A @ Wm[a:]; P = -CW[:, a:].T @ np.linalg.solve(CW[:, :a] - CW[:, a:] @ A.T, C); P[:, a:] += np.eye(m); return P
GD = {"chọn": ((141, 177), (141, 229)), "đánh giá": ((177, 229), (229, 281))}          # (tuần lấy sai số để ước lượng W), (tuần đặt hàng được hòa giải)
if not os.path.exists(FILE_DB):
    t0 = time.time(); BOT = {f"{m}|{x}": np.zeros((H, N, W - T0), np.float32) for m in MH for x in CACH}; SAI = {}; dong = np.cumsum([0] + [c["nb"] for c in CAY])
    for j, c in enumerate(CAY):
        S, m, Yn = c["S"], c["nb"], c["Y"]; nn = len(S); on = KE[c["rows"], T0:].astype(float); q = slice(dong[j], dong[j + 1]); okc = ok_nut(c, OK_SAU); okt = ok_nut(c, OK_HOC[T_TR]); thang = np.array([np.abs(np.diff(Yn[i, :T_TR][okt[i]])).mean() if okt[i].sum() > 2 else 0 for i in range(nn)]); c["thang"] = np.where(thang > 0, thang, np.nan)
        Pm = lambda Wm: ma_tran_P(S, m, Wm); P_OLS = Pm(np.eye(nn)); LP = lambda E: {"OLS": P_OLS, "WLS": Pm(np.diag(np.maximum(E.var(1), SD_SAN ** 2))), "MinT-shrink": Pm(W_shrink(E) + 1e-6 * np.eye(nn))}
        for mh in MH:
            F = c["F"][mh]; F[:, -m:] *= on[None]  # chưa lên kệ lúc đặt hàng: dự báo 0
            for g, ((r0, r1), (a, b)) in GD.items():
                E = Yn[:, r0:r1] - F[0][:, r0 - T0:r1 - T0]; doan = [(LP(E), max(a, r1), b)]          # W_h tỉ lệ với W_1 nên dùng chung cho mọi h
                if a < r1:                         # tuần 141–176 trùng với tuần ước lượng W: chia khối 6 tuần, W của mỗi khối lấy từ các khối còn lại, để σ không bị thấp giả tạo
                    for u in range(a, r1, 6): doan.append((LP(np.delete(E, np.arange(u - r0, u + 6 - r0), 1)), u, u + 6))
                for h in range(H):
                    Fh = F[h][:, a - T0:b - T0]; d0, d1 = max(a, 177), min(b, W - h); ds_ = [("Gốc", Fh)]
                    for x in CACH:
                        f = Fh[-m:] if x == "BU" else np.concatenate([np.clip(P[x] @ Fh[:, u - a:v - a], 0, None) for P, u, v in doan[1:] + doan[:1]], 1) * on[:, a - T0:b - T0]; BOT[f"{mh}|{x}"][h, q, a - T0:b - T0] = f; ds_.append((x, S @ f))
                    k = okc[:, d0 + h:d1 + h]
                    for x, G in ds_: e = np.where(k, np.abs(Yn[:, d0 + h:d1 + h] - G[:, d0 - a:d1 - a]), 0).sum(1) / np.maximum(k.sum(1), 1); SAI.setdefault((g, mh, x, h + 1), []).append(np.where(k.any(1), e, np.nan) / c["thang"])
        print(f"{c['dept']:12s} hòa giải xong ({time.time() - t0:.0f} s)", flush=True)
    tg = np.concatenate([c["tang"] for c in CAY]); MASE = pd.DataFrame([dict(giai_doan=g, mo_hinh=mh, hoa_giai=x, h=h, tang=TANG[l], MASE=np.nanmean(np.concatenate(v)[tg == l])) for (g, mh, x, h), v in SAI.items() for l in range(4)]); MASE.to_csv(os.path.join("data", f"mase_tuan7_{BANG}.csv"), index=False)
    hang = np.concatenate([c["rows"] for c in CAY]); np.savez(FILE_DB, YB=Y[hang].astype(np.float32), KE=KE[hang], OK=OK_SAU[hang], thang=np.concatenate([c["thang"][-c["nb"]:] for c in CAY]), item=info.loc[hang, "item_id"].to_numpy().astype(str), store=info.loc[hang, "store_id"].to_numpy().astype(str), dept=info.loc[hang, "dept_id"].to_numpy().astype(str), **BOT)
Z = np.load(FILE_DB); MASE = pd.read_csv(os.path.join("data", f"mase_tuan7_{BANG}.csv")); YB = Z["YB"].astype(float); KEB, OKB, THANG = Z["KE"], Z["OK"], Z["thang"]; ITEM, STORE = Z["item"], Z["store"]; DON = [f"{m}|{x}" for m in MH for x in CACH]; TEN = {t: t.replace("|", " + ") for t in DON}; BOT = {t: Z[t].astype(np.float32) for t in DON}
print("Dự báo từng tuần h = 1..4 của 20 phương án:", BOT[DON[0]].shape)
import lightgbm as lgb
FILE_7 = os.path.join("data", f"tam_doi_chung_tuan7_{BANG}.npz"); HM = 3; TAU = np.array([.1, .25, .4, .5, .6, .7, .8, .9, .95, .975, .99])
TS_LGB = dict(objective="tweedie", tweedie_variance_power=1.1, n_estimators=500, learning_rate=0.05, num_leaves=127, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=0, verbose=-1)
TS_PV = dict(objective="reg:quantileerror", quantile_alpha=TAU, n_estimators=200, learning_rate=0.08, max_depth=7, min_child_weight=50, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0)
if not os.path.exists(FILE_7):
    GOC = [bien_goc(c, j) for j, c in enumerate(CAY)]; F7 = [np.zeros((HM, len(c["Y"]), W - T0)) for c in CAY]
    for T, a, b in MOC:                            # LightGBM Tweedie: cùng đặc trưng, cùng mốc học, dự báo trực tiếp từng tuần như XGBoost; tham số đặt trước, không dò
        t0 = time.time()
        for h in range(1, HM + 1):
            Xs, ys = [], []; e = T - h + 1
            for c, (B, s) in zip(CAY, GOC): k = (ok_nut(c, OK_HOC[T])[:, 52 + h - 1:T] & ok_nut(c, KE)[:, 52:e]).ravel(); Xs.append(bien_h(c, B, s, h, 52, e).reshape(-1, B.shape[-1] + 1 + ML.shape[1])[k]); ys.append(np.clip(c["Y"][:, 52 + h - 1:T] / s[:, 52:e], 0, 20).ravel()[k].astype(np.float32))
            Xs, ys = np.concatenate(Xs), np.concatenate(ys); mo = lgb.LGBMRegressor(**TS_LGB).fit(Xs, ys); del Xs, ys
            for c, (B, s), f in zip(CAY, GOC, F7): f[h - 1][:, a - T0:b - T0] = np.clip(mo.predict(bien_h(c, B, s, h, a, b).reshape(-1, B.shape[-1] + 1 + ML.shape[1])).reshape(len(B), -1), 0, None) * s[:, a:b]
        print(f"LightGBM Tweedie học tới tuần {T - 1}: {time.time() - t0:.0f} s", flush=True)
if not os.path.exists(FILE_7):
    dong = np.cumsum([0] + [c["nb"] for c in CAY]); PV = {}
    def bien_pv(c, B, s, L, a, b):                 # tầng đáy; thêm tổng doanh số cùng kỳ năm trước, lịch tuần này và tổng sự kiện, SNAP của L + 1 tuần tới
        m = c["nb"]; t = np.arange(a, b); cy = np.cumsum(np.c_[np.zeros(m), c["Y"][-m:]], 1); cm = np.cumsum(np.r_[np.zeros((1, ML.shape[1])), ML], 0)[:, [0, 5]]
        return np.concatenate([B[-m:, a:b], ((cy[:, t + L + 1 - 52] - cy[:, t - 52]) / s[-m:, a:b])[..., None].astype(np.float32), np.broadcast_to(np.c_[ML[t], cm[t + L + 1] - cm[t]][None].astype(np.float32), (m, b - a, ML.shape[1] + 2))], -1)
    for L in (1, 2):                               # XGBoost dự báo THẲNG phân vị của tổng nhu cầu L + 1 tuần; S = phân vị đó, không cần giả định k·σ
        PV[L] = np.zeros((len(TAU), N, W - T0), np.float32)
        for T, a, b in MOC:
            t0 = time.time(); Xs, ys = [], []; e = T - L
            for c, (B, s) in zip(CAY, GOC):
                m = c["nb"]; cy = np.cumsum(np.c_[np.zeros(m), c["Y"][-m:]], 1); co_ = np.cumsum(np.c_[np.zeros(m), OK_HOC[T][c["rows"]]], 1); t = np.arange(52, e); k = ((co_[:, t + L + 1] - co_[:, t]) == L + 1).ravel(); X = bien_pv(c, B, s, L, 52, e)
                Xs.append(X.reshape(-1, X.shape[-1])[k]); ys.append(np.clip((cy[:, t + L + 1] - cy[:, t]) / s[-m:, 52:e], 0, 20 * (L + 1)).ravel()[k].astype(np.float32))
            Xs, ys = np.concatenate(Xs), np.concatenate(ys); mo = xgb.XGBRegressor(**TS_PV).fit(Xs, ys); del Xs, ys
            for j, (c, (B, s)) in enumerate(zip(CAY, GOC)):
                m = c["nb"]; X = bien_pv(c, B, s, L, a, b); q = np.maximum.accumulate(np.clip(mo.predict(X.reshape(-1, X.shape[-1])), 0, None), 1).reshape(m, b - a, -1) * (s[-m:, a:b] * KE[c["rows"], a:b])[..., None]; PV[L][:, dong[j]:dong[j + 1], a - T0:b - T0] = q.transpose(2, 0, 1)
            print(f"Phân vị L = {L}, học tới tuần {T - 1}: {time.time() - t0:.0f} s", flush=True)
if not os.path.exists(FILE_7):
    t0 = time.time(); B7 = {f"LightGBM|{x}": np.zeros((HM, N, W - T0), np.float32) for x in CACH}
    for j, c in enumerate(CAY):                    # hòa giải LightGBM giống hệt các mô hình khác
        S, m, Yn, F = c["S"], c["nb"], c["Y"], F7[j]; nn = len(S); on = KE[c["rows"], T0:].astype(float); F[:, -m:] *= on[None]; q = slice(dong[j], dong[j + 1]); P_OLS = ma_tran_P(S, m, np.eye(nn)); LP = lambda E: {"OLS": P_OLS, "WLS": ma_tran_P(S, m, np.diag(np.maximum(E.var(1), SD_SAN ** 2))), "MinT-shrink": ma_tran_P(S, m, W_shrink(E) + 1e-6 * np.eye(nn))}
        for g, ((r0, r1), (a, b)) in GD.items():
            E = Yn[:, r0:r1] - F[0][:, r0 - T0:r1 - T0]; doan = ([(LP(np.delete(E, np.arange(u - r0, u + 6 - r0), 1)), u, u + 6) for u in range(a, r1, 6)] if a < r1 else []) + [(LP(E), max(a, r1), b)]
            for h in range(HM):
                for x in CACH: B7[f"LightGBM|{x}"][h, q, a - T0:b - T0] = F[h][-m:, a - T0:b - T0] if x == "BU" else np.concatenate([np.clip(P[x] @ F[h][:, u - T0:v - T0], 0, None) for P, u, v in doan], 1) * on[:, a - T0:b - T0]
        print(f"{c['dept']:12s} hòa giải LightGBM xong ({time.time() - t0:.0f} s)", flush=True)
    np.savez(FILE_7, TAU=TAU, PV1=PV[1], PV2=PV[2], **B7); del B7, PV, F7, GOC
