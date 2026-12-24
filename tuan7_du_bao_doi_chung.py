"""Tuần 7: học hai đối chứng mạnh trên M5-CA rồi lưu data/tam_doi_chung_tuan7.npz (khoảng 45 phút trên CPU 2 nhân).
LightGBM Tweedie (hòa giải BU, OLS, WLS, MinT-shrink) và XGBoost dự báo thẳng phân vị của tổng nhu cầu L + R tuần.
Cùng đặc trưng, mốc học và cách chống rò rỉ như tuan6_du_bao_tung_tuan.ipynb. Notebook tuan7_cung_muc_phuc_vu.ipynb tự gọi file này."""
import matplotlib; matplotlib.use("Agg")
import os, json, time, warnings, logging
import numpy as np, pandas as pd, matplotlib.pyplot as plt, numba as nb, xgboost as xgb
warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})
DIR = os.path.join("data", "m5"); FILE_DB = os.path.join("data", "tam_du_bao_tuan6.npz"); FILE_DA = os.path.join("data", "tam_deepar_tuan6.npz")
H = 4                                              # dự báo tối đa 4 tuần: đủ cho L = 3, R = 1
T0, T_A, T_TR, T_TE = 141, 141, 177, 229           # mốc học: tới tuần 140, 176, 228
MOC = [(T_A, 141, 177), (T_TR, 177, 229), (T_TE, 229, 281)]    # (học tới trước tuần, dự báo cho các tuần đặt hàng từ, tới trước)
MH = ["MA4", "SES", "AutoETS", "XGBoost", "DeepAR"]; CACH = ["BU", "OLS", "WLS", "MinT-shrink"]
TANG = ["Nhóm hàng", "Nhóm hàng × cửa hàng", "Mặt hàng", "Mặt hàng × cửa hàng"]
cal = pd.read_csv(os.path.join(DIR, "calendar.csv"), parse_dates=["date"]); cal["d"] = [f"d_{i + 1}" for i in range(len(cal))]
a = pd.read_csv(os.path.join(DIR, "sales_train_evaluation.csv")); a = a[a["state_id"] == "CA"]
b = pd.read_csv(os.path.join(DIR, "sales_test_evaluation.csv")); a = a.merge(b[["item_id", "store_id"] + [c for c in b if c.startswith("d_")]], on=["item_id", "store_id"], how="left")
ngay_c = [c for c in a if c.startswith("d_")]; wk = cal.set_index("d").loc[ngay_c, "wm_yr_wk"].to_numpy(); tuan, vt = np.unique(wk, return_inverse=True)
X = a[ngay_c].to_numpy(np.float32); Y = np.stack([X[:, vt == j].sum(1) for j in range(len(tuan))], 1); du = np.bincount(vt) == 7
Y, tuan = Y[:, du].astype(float), tuan[du]; info = a[["item_id", "dept_id", "store_id"]].reset_index(drop=True); del X, a, b; N, W = Y.shape
sp = pd.read_csv(os.path.join(DIR, "sell_prices.csv")); sp = sp[sp["store_id"].str.startswith("CA") & sp["wm_yr_wk"].isin(tuan)]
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
them = pd.DataFrame({"date": pd.date_range(cal["date"].iloc[-1] + pd.Timedelta(days=1), periods=(W + H - 1) * 7 - len(cal))}); them["w"] = (them["date"] - cal["date"].iloc[0]).dt.days // 7; them["snap_CA"] = (them["date"].dt.day <= 10).astype(int)
for ngay, loai in {"2016-07-04": "National", "2016-07-06": "Religious"}.items(): them.loc[them["date"] == ngay, ["event_name_1", "event_type_1"]] = [ngay, loai]
c2 = pd.concat([c2, them], ignore_index=True); c2["su_kien"] = c2["event_name_1"].notna().astype(int) + c2["event_name_2"].notna().astype(int)
for ten, loai in {"the_thao": "Sporting", "van_hoa": "Cultural", "quoc_le": "National", "ton_giao": "Religious"}.items(): c2[ten] = (c2["event_type_1"] == loai).astype(int) + (c2["event_type_2"] == loai).astype(int)
LICH = c2.groupby("w").agg(su_kien=("su_kien", "sum"), the_thao=("the_thao", "sum"), van_hoa=("van_hoa", "sum"), quoc_le=("quoc_le", "sum"), ton_giao=("ton_giao", "sum"), snap=("snap_CA", "sum"), ngay=("date", "min"))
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
        S = np.vstack([np.ones((1, m)), (st[None] == np.array([f"CA_{i}" for i in range(1, 5)])[:, None]), (it[None] == its[:, None]), np.eye(m)]).astype(float); on = KE[r].astype(float); w = TS[r]; mau = S @ (w * on); co_ = mau > 0
        cay.append(dict(dept=d, rows=r, S=S, nb=m, ni=ni, tang=np.repeat([0, 1, 2, 3], [1, 4, ni, m]), Y=S @ Y[r], KE=S @ on > 0,
                        gia=np.where(co_, S @ (w * on * G[r]) / np.maximum(mau, 1e-9), 1.0), giam=np.where(co_, S @ (w * on * GG[r]) / np.maximum(mau, 1e-9), 0.0), ke=mau / (S @ w)))
    return cay
def ok_nut(c, M):                                  # cờ dùng được của từng nút: 2 tầng trên luôn dùng, mặt hàng cần có trên kệ, tầng đáy theo M
    T = M.shape[1]; k = c["KE"][:, :T].copy(); k[:5] = True; k[-c["nb"]:] = M[c["rows"]]; return k
CAY = dung_cay(Y, GIA); print(f"{len(CAY)} cây, {sum(len(c['S']) for c in CAY)} nút, tầng đáy {sum(c['nb'] for c in CAY)} chuỗi")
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
SD_SAN = 0.5
def W_shrink(E):
    E = E - E.mean(1, keepdims=True); T = E.shape[1]; sd = np.maximum(E.std(1, ddof=1), SD_SAN); Z = E / sd[:, None]; R = Z @ Z.T / (T - 1); w2 = (Z ** 2) @ (Z ** 2).T
    v = T / (T - 1) ** 3 * (w2 - T * (R * (T - 1) / T) ** 2); off = ~np.eye(len(E), dtype=bool); lam = np.clip(v[off].sum() / (R[off] ** 2).sum(), 0, 1); return (lam * np.eye(len(E)) + (1 - lam) * R) * np.outer(sd, sd)
def ma_tran_P(S, m, Wm):                           # P = J - J W C' (C W C')^-1 C với C = [I, -A]: tương đương (S'W^-1 S)^-1 S'W^-1 nhưng chỉ giải hệ cỡ số nút tổng
    n = len(S); a = n - m; A = S[:a]; C = np.c_[np.eye(a), -A]; CW = Wm[:a] - A @ Wm[a:]; P = -CW[:, a:].T @ np.linalg.solve(CW[:, :a] - CW[:, a:] @ A.T, C); P[:, a:] += np.eye(m); return P
GD = {"chọn": ((141, 177), (141, 229)), "đánh giá": ((177, 229), (229, 281))}          # (tuần lấy sai số để ước lượng W), (tuần đặt hàng được hòa giải)
import lightgbm as lgb
FILE_7 = os.path.join("data", "tam_doi_chung_tuan7.npz"); HM = 3; TAU = np.array([.1, .25, .4, .5, .6, .7, .8, .9, .95, .975, .99])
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
