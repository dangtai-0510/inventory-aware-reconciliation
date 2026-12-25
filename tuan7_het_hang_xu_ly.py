"""Tuần 7: phần bổ sung cho phép thử hết hàng trên M5. Kế hoạch: tuan7_khoa_bo_sung.md (X1, X2).
Cách chạy: python tuan7_het_hang_xu_ly.py CA bu 10 20     (biết tuần nào kho về 0, bù bằng trung bình 8 tuần rồi học lại SES, XGBoost)
           python tuan7_het_hang_xu_ly.py CA kv 10 20     (như trên, bù bằng kỳ vọng có điều kiện)
           python tuan7_het_hang_xu_ly.py CA lgb 10 20    (LightGBM Tweedie, không biết tuần hết hàng)
Cần các file data/tam_het_hang_tuan7_<bang>_<mức>.npz do tuan7_het_hang.py tạo."""
import matplotlib; matplotlib.use("Agg")
import pickle, time; T_ = time.time()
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
NHU_CAU = Y.copy()                                 # doanh số gốc = nhu cầu thật trong phép thử này
@nb.njit(parallel=True)
def kho_gia_lap(D, KE, c, cua=13):                 # chờ 1 tuần, S = c × 2 × trung bình 13 tuần trên kệ trước đó của nhu cầu thật, ít nhất 1
    B = D.copy()
    for i in nb.prange(len(D)):
        ton = -1.0; ong = 0.0
        for t in range(D.shape[1]):
            if not KE[i, t]: continue
            v = 0.0; m = 0; u = t - 1
            while u >= 0 and m < cua:
                if KE[i, u]: v += D[i, u]; m += 1
                u -= 1
            S = max(np.floor(c * 2 * (v / m if m else 0.0) + 0.5), 1.0)
            if m < 4: continue                     # 4 tuần đầu mới lên kệ: chưa giả lập
            if ton < 0: ton = S; ong = 0.0
            ton += ong; ong = max(S - ton, 0.0); b = min(ton, D[i, t]); ton -= b; B[i, t] = b
    return B
def tao_hut(muc):                                  # dò c để tỷ lệ tuần trên kệ bị hụt gần muc % nhất
    if muc == 0: return NHU_CAU.copy(), np.inf
    a, b = 0.2, 6.0
    for _ in range(30):
        c = (a + b) / 2; B = kho_gia_lap(NHU_CAU, KE, c); p = 100 * ((B < NHU_CAU) & KE).sum() / KE.sum()
        if p > muc: a = c
        else: b = c
    return B, c
# Lịch: sự kiện và SNAP đã công bố trước nên được dùng cho tuần tương lai. File lịch hết ở tuần 281 nên nối thêm 3 tuần (18/6 – 8/7/2016)
c2 = cal.copy(); c2["w"] = (c2["date"] - cal["date"].iloc[0]).dt.days // 7
them = pd.DataFrame({"date": pd.date_range(cal["date"].iloc[-1] + pd.Timedelta(days=1), periods=(W + H - 1) * 7 - len(cal))}); them["w"] = (them["date"] - cal["date"].iloc[0]).dt.days // 7; them[f"snap_{BANG}"] = them["date"].dt.day.isin(SNAP).astype(int)
for ngay, loai in {"2016-07-04": "National", "2016-07-06": "Religious"}.items(): them.loc[them["date"] == ngay, ["event_name_1", "event_type_1"]] = [ngay, loai]
c2 = pd.concat([c2, them], ignore_index=True); c2["su_kien"] = c2["event_name_1"].notna().astype(int) + c2["event_name_2"].notna().astype(int)
for ten, loai in {"the_thao": "Sporting", "van_hoa": "Cultural", "quoc_le": "National", "ton_giao": "Religious"}.items(): c2[ten] = (c2["event_type_1"] == loai).astype(int) + (c2["event_type_2"] == loai).astype(int)
LICH = c2.groupby("w").agg(su_kien=("su_kien", "sum"), the_thao=("the_thao", "sum"), van_hoa=("van_hoa", "sum"), quoc_le=("quoc_le", "sum"), ton_giao=("ton_giao", "sum"), snap=(f"snap_{BANG}", "sum"), ngay=("date", "min"))
LICH["su_kien_tuan_sau"] = np.r_[LICH["su_kien"].to_numpy()[1:], 0]; tn = LICH["ngay"].dt.isocalendar().week.to_numpy().astype(float); LICH["woy_sin"], LICH["woy_cos"] = np.sin(2 * np.pi * tn / 52.18), np.cos(2 * np.pi * tn / 52.18); LICH["thang"] = LICH["ngay"].dt.month
TUAN_NAM = np.minimum(tn.astype(int), 52) - 1; assert len(LICH) == W + H - 1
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
H3=3
def hg1(Fs):                       # hòa giải một mô hình, giống hệt cách làm của 20 phương án gốc
    B_={x:np.zeros((H3,N,W-T0),np.float32) for x in CACH};dong=np.cumsum([0]+[c['nb'] for c in CAY])
    for j,c in enumerate(CAY):
        S,m,Yn=c['S'],c['nb'],c['Y'];nn=len(S);on=KE[c['rows'],T0:].astype(float);q=slice(dong[j],dong[j+1]);Pm=lambda Wm:ma_tran_P(S,m,Wm);P_OLS=Pm(np.eye(nn))
        LP=lambda E:{'OLS':P_OLS,'WLS':Pm(np.diag(np.maximum(E.var(1),SD_SAN**2))),'MinT-shrink':Pm(W_shrink(E)+1e-6*np.eye(nn))}
        F=Fs[j].copy();F[:,-m:]*=on[None]
        for g_,((r0,r1),(a,b)) in GD.items():
            E=Yn[:,r0:r1]-F[0][:,r0-T0:r1-T0];doan=[(LP(E),max(a,r1),b)]
            if a<r1:
                for u in range(a,r1,6): doan.append((LP(np.delete(E,np.arange(u-r0,u+6-r0),1)),u,u+6))
            for h in range(H3):
                Fh=F[h][:,a-T0:b-T0]
                for x in CACH: B_[x][h,q,a-T0:b-T0]=Fh[-m:] if x=='BU' else np.concatenate([np.clip(P[x]@Fh[:,u-a:v-a],0,None) for P,u,v in doan[1:]+doan[:1]],1)*on[:,a-T0:b-T0]
    return B_
def db_ses(Yn, T, luoi=(0.05, 0.1, 0.2, 0.3, 0.5)):
    Fs = np.full((len(luoi),) + Yn.shape, np.nan)
    for j, al in enumerate(luoi):
        l = Yn[:, :4].mean(1)
        for t in range(1, W): l = al * Yn[:, t - 1] + (1 - al) * l if t > 1 else l; Fs[j, :, t] = l
    return Fs[np.nanmean((Fs[:, :, 52:T] - Yn[None, :, 52:T]) ** 2, 2).argmin(0), np.arange(len(Yn))]
@nb.njit(parallel=True)
def kho_ve_0(D, KE, c, cua=13):                    # chạy lại đúng kho giả lập trong tuan7_het_hang.py, trả về tuần nào cuối tuần kho về 0 (thứ nhà bán lẻ ghi được)
    H0 = np.zeros(D.shape, np.bool_)
    for i in nb.prange(len(D)):
        ton = -1.0; ong = 0.0
        for t in range(D.shape[1]):
            if not KE[i, t]: continue
            v = 0.0; m = 0; u = t - 1
            while u >= 0 and m < cua:
                if KE[i, u]: v += D[i, u]; m += 1
                u -= 1
            S = max(np.floor(c * 2 * (v / m if m else 0.0) + 0.5), 1.0)
            if m < 4: continue
            if ton < 0: ton = S; ong = 0.0
            ton += ong; ong = max(S - ton, 0.0); b = min(ton, D[i, t]); ton -= b; H0[i, t] = ton <= 0
    return H0
@nb.njit(parallel=True)
def bu_hang(Y, KE, H0, cua=8):                     # tuần kho về 0: lấy max(doanh số ghi được, trung bình 8 tuần còn hàng gần nhất TRƯỚC đó)
    Z = Y.copy()
    for i in nb.prange(len(Y)):
        for t in range(Y.shape[1]):
            if not H0[i, t]: continue
            v = 0.0; m = 0; u = t - 1
            while u >= 0 and m < cua:
                if KE[i, u] and not H0[i, u]: v += Y[i, u]; m += 1
                u -= 1
            if m: Z[i, t] = max(Y[i, t], v / m)
    return Z
@nb.njit
def ky_vong_chan(m, phi, s):                       # E[D | D >= s], D nhị thức âm có trung bình m, phương sai phi × m (phi = 1: Poisson)
    if m <= 0: return s
    if phi > 1.0001: r = m / (phi - 1); p = np.exp(-r * np.log(phi)); q = 1 - 1 / phi
    else: r = 0.0; p = np.exp(-m); q = 0.0
    tren = 0.0; duoi = 0.0; d = 0; tran = int(s + 10 * np.sqrt(phi * m) + 5 * m + 20)
    while d <= tran:
        if d >= s: tren += d * p; duoi += p
        p *= (d + r) / (d + 1) * q if r > 0 else m / (d + 1); d += 1
    return tren / duoi if duoi > 1e-12 else s + 1.0
@nb.njit(parallel=True)
def bu_ky_vong(Y, KE, H0):                         # tuần kho về 0: nhu cầu ít nhất bằng số bán được -> thay bằng kỳ vọng có điều kiện; chỉ dùng các tuần trước đó (số đã bù)
    Z = Y.copy()
    for i in nb.prange(len(Y)):
        for t in range(Y.shape[1]):
            if not H0[i, t]: continue
            v = 0.0; m = 0; v2 = 0.0; w2 = 0.0; k = 0; u = t - 1
            while u >= 0 and k < 26:
                if KE[i, u]:
                    if m < 13: v += Z[i, u]; m += 1
                    v2 += Z[i, u]; w2 += Z[i, u] ** 2; k += 1
                u -= 1
            if m < 4: continue
            tb = v / m; tb2 = v2 / k; phi = min(max((w2 / k - tb2 ** 2) / tb2, 1.0), 5.0) if tb2 > 0 else 1.0; Z[i, t] = max(Y[i, t], ky_vong_chan(tb, phi, Y[i, t]))
    return Z
KIEU = sys.argv[2]; assert KIEU in ("bu", "kv", "lgb")
if KIEU == "lgb":
    import lightgbm as lgb
    TS_LGB = dict(objective="tweedie", tweedie_variance_power=1.1, n_estimators=500, learning_rate=0.05, num_leaves=127, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=0, verbose=-1)
hoc = (lambda: xgb.XGBRegressor(**TS_XGB)) if KIEU != "lgb" else (lambda: lgb.LGBMRegressor(**TS_LGB)); TEN = "XGBoost" if KIEU != "lgb" else "LightGBM"
for muc in map(int, sys.argv[3:]):
    ra_ = os.path.join("data", f"tam_het_hang_tuan7_{BANG}_{muc}_{KIEU}.npz")
    if os.path.exists(ra_): print("đã có", ra_); continue
    Y, c_kho = tao_hut(muc); goc = np.load(os.path.join("data", f"tam_het_hang_tuan7_{BANG}_{muc}.npz")); vt = {(a, b): i for i, (a, b) in enumerate(zip(info["item_id"], info["store_id"]))}; hg = np.array([vt[a, b] for a, b in zip(goc["item"], goc["store"])]); assert np.abs(Y[hg] - goc["YQ"]).max() < 1e-4      # đúng dữ liệu bị hụt đã dùng
    if KIEU != "lgb": H0 = kho_ve_0(NHU_CAU, KE, c_kho); hut = (Y < NHU_CAU) & KE; assert (H0 | ~hut).all(); Z = (bu_hang if KIEU == "bu" else bu_ky_vong)(Y, KE, H0); print(f"{BANG} mức {muc}%: tuần kho về 0 {100 * H0.sum() / KE.sum():.1f}% (bị hụt thật {100 * hut.sum() / KE.sum():.1f}%); tổng doanh số so với nhu cầu thật: trước khi bù {100 * (Y.sum() / NHU_CAU.sum() - 1):+.1f}%, sau khi bù {100 * (Z.sum() / NHU_CAU.sum() - 1):+.1f}%", flush=True); Y = Z
    OK_HOC = {T: KE[:, :T] & ~co(T) for T in (T_A, T_TR, T_TE)}; CAY = dung_cay(Y, GIA); GOC = [bien_goc(c, j) for j, c in enumerate(CAY)]; FX = [np.zeros((H3, len(c["Y"]), W - T0), np.float32) for c in CAY]; bo = [(TEN, FX)]
    if KIEU != "lgb": bo.append(("SES", [np.concatenate([np.repeat(db_ses(c["Y"], T)[None, :, a:b], H3, 0) for T, a, b in MOC], 2).astype(np.float32) for c in CAY]))
    for T, a, b in MOC:
        for h in range(1, H3 + 1):
            t0 = time.time(); Xs, ys = [], []
            for c, (B, s) in zip(CAY, GOC): e = T - h + 1; k = (ok_nut(c, OK_HOC[T])[:, 52 + h - 1:T] & ok_nut(c, KE)[:, 52:e]).ravel(); X = bien_h(c, B, s, h, 52, e).reshape(-1, 28); Xs.append(X[k]); ys.append(np.clip(c["Y"][:, 52 + h - 1:T] / s[:, 52:e], 0, 20).ravel()[k].astype(np.float32))
            mo = hoc().fit(np.concatenate(Xs), np.concatenate(ys)); del Xs, ys, X
            for j, (c, (B, s)) in enumerate(zip(CAY, GOC)): FX[j][h - 1][:, a - T0:b - T0] = np.clip(mo.predict(bien_h(c, B, s, h, a, b).reshape(-1, 28)).reshape(len(B), -1), 0, None) * s[:, a:b]
            print(f"  T={T} h={h}: {time.time() - t0:.0f} s", flush=True)
    hang = np.concatenate([c["rows"] for c in CAY]); np.savez(ra_, YQ=Y[hang].astype(np.float32), item=info.loc[hang, "item_id"].to_numpy().astype(str), store=info.loc[hang, "store_id"].to_numpy().astype(str), **{f"{m}|{x}": v for m, F_ in bo for x, v in hg1(F_).items()}); print("đã lưu", ra_, f"({time.time() - T_:.0f} s)", flush=True); del CAY, GOC, FX, bo
print("XONG", BANG, KIEU)
