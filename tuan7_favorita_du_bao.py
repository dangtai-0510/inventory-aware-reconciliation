"""Tuần 7: dự báo cho Favorita (các cửa hàng Guayaquil). Cách làm khóa trước trong tuan7_khoa_favorita.md.
Cần data/favorita_thu_gon.zip (tạo bằng thu_gon_favorita.py). Lưu data/tam_favorita_tuan7.npz. Khoảng 30-60 phút trên CPU 2 nhân."""
import io, os, time, zipfile
import numpy as np, pandas as pd, xgboost as xgb, lightgbm as lgb
FILE_ZIP = os.path.join("data", "favorita_thu_gon.zip"); FILE_F = os.path.join("data", "tam_favorita_tuan7.npz")
W, H, T0 = 240, 3, 100; MOC = [(100, 100, 136), (136, 136, 188), (188, 188, 240)]; CACH = ["BU", "OLS", "WLS", "MinT-shrink"]; SD_SAN = 0.5
GD = {"chọn": ((100, 136), (100, 188)), "đánh giá": ((136, 188), (188, 240))}     # (tuần ước lượng W), (tuần đặt hàng được hòa giải)
TS_XGB = dict(n_estimators=500, learning_rate=0.05, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0)
TS_LGB = dict(objective="tweedie", tweedie_variance_power=1.1, n_estimators=500, learning_rate=0.05, num_leaves=127, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=2, random_state=0, verbose=-1)

def doc():
    with zipfile.ZipFile(FILE_ZIP) as z:
        d = np.load(io.BytesIO(z.read("favorita_tuan.npz"))); d = {k: d[k] for k in d.files}; it = pd.read_csv(io.BytesIO(z.read("items.csv"))).set_index("item_nbr"); le = pd.read_csv(io.BytesIO(z.read("holidays_events.csv")), parse_dates=["date"])
    kh = d["hang"].astype(np.int64) * 1000 + d["cua_hang"]; u, i = np.unique(kh, return_inverse=True); Y, KM = np.zeros((len(u), W)), np.zeros((len(u), W)); Y[i, d["tuan"]] = d["ban"]; KM[i, d["tuan"]] = d["ngay_km"] / 7
    giu = (Y[:, 123:136] > 0).any(1); Y, KM, u = Y[giu], KM[giu], u[giu]; hang, cua = u // 1000, u % 1000        # chỉ nhìn 13 tuần ngay trước tập chọn
    info = pd.DataFrame({"hang": hang, "cua": cua, "nhom": it.loc[hang, "family"].to_numpy()}); print(f"{len(kh):,} dòng tuần; {len(giu):,} chuỗi, giữ {giu.sum():,}; {info.hang.nunique():,} mặt hàng, {info.cua.nunique()} cửa hàng, {info.nhom.nunique()} nhóm hàng"); return Y, KM, info, le
def truot(A, k): c = np.cumsum(np.c_[np.zeros(len(A)), A], 1); B = np.full(A.shape, np.nan); B[:, k:] = (c[:, k:-1] - c[:, :-k - 1]) / k; return B
def lui(A, k): B = np.full(A.shape, np.nan); B[:, k:] = A[:, :-k]; return B
def dang_ban(Y): return np.nan_to_num(np.concatenate([np.stack([Y[:, max(0, t - 13):t].sum(1) if t else np.zeros(len(Y)) for t in range(Y.shape[1])], 1)], 1)) > 0      # có bán trong 13 tuần trước t: biết được ở đầu tuần t
def lich(le):
    ng = pd.date_range("2013-01-07", periods=(W + H - 1) * 7); d = pd.DataFrame({"date": ng, "w": np.arange(len(ng)) // 7}); q = le[(le["locale"] == "National") & (le["type"] != "Work Day") & ~le["transferred"].astype(str).str.lower().eq("true") & ~le["description"].str.contains("Terremoto", case=False)]
    d["le"] = d["date"].map(q.groupby("date").size()).fillna(0); d["nghi"] = d["date"].map(q[q["type"] != "Event"].groupby("date").size()).fillna(0); L = d.groupby("w").agg(le=("le", "sum"), nghi=("nghi", "sum"), ngay=("date", "min")); L["sau"] = np.r_[L["le"].to_numpy()[1:], 0]; tn = L["ngay"].dt.isocalendar().week.to_numpy().astype(float)
    return np.c_[L["le"], L["nghi"], L["sau"], np.sin(2 * np.pi * tn / 52.18), np.cos(2 * np.pi * tn / 52.18), L["ngay"].dt.month].astype(np.float32)
def dung_cay(Y, KM, info):
    KE = dang_ban(Y); c_ = np.cumsum(np.c_[np.zeros(len(Y)), Y], 1); tt = np.arange(W); TS = c_[:, tt] - c_[:, np.maximum(tt - 52, 0)] + 1e-3; K1, K4 = np.nan_to_num(lui(KM, 1)), np.nan_to_num(truot(KM, 4)); cay = []
    for d in np.unique(info["nhom"]):
        r = np.where(info["nhom"] == d)[0]; r = r[np.lexsort((info["cua"].to_numpy()[r], info["hang"].to_numpy()[r]))]; it, st = info["hang"].to_numpy()[r], info["cua"].to_numpy()[r]; its, sts = np.unique(it), np.unique(st); m = len(r)
        A = np.vstack([np.ones((1, m)), st[None] == sts[:, None], it[None] == its[:, None]]).astype(np.float32); SS = lambda X, A=A: np.vstack([A @ X, X]); on = KE[r].astype(float); w = TS[r]; mau = np.maximum(SS(w * on), 1e-9)
        cay.append(dict(nhom=d, rows=r, A=A, nb=m, nt=1 + len(sts), tang=np.repeat([0, 1, 2, 3], [1, len(sts), len(its), m]), Y=SS(Y[r]), KE=SS(on) > 0, km1=SS(w * on * K1[r]) / mau, km4=SS(w * on * K4[r]) / mau, ke=mau / SS(w)))
    return cay, KE
def ok_nut(c, T): k = c["KE"][:, :T].copy(); k[:c["nt"]] = True; return k
def db_ses(Yn, T, luoi=(0.05, 0.1, 0.2, 0.3, 0.5)):
    Fs = np.full((len(luoi),) + Yn.shape, np.nan)
    for j, al in enumerate(luoi):
        l = Yn[:, :4].mean(1)
        for t in range(1, Yn.shape[1]): l = al * Yn[:, t - 1] + (1 - al) * l if t > 1 else l; Fs[j, :, t] = l
    return Fs[np.nanmean((Fs[:, :, 52:T] - Yn[None, :, 52:T]) ** 2, 2).argmin(0), np.arange(len(Yn))]
def bien_goc(c, j):                                # như M5; giá thay bằng khuyến mãi tuần trước và trung bình 4 tuần trước
    Yn = c["Y"]; tb13 = truot(Yn, 13); tb0 = lui(np.cumsum(Yn, 1) / np.arange(1, Yn.shape[1] + 1), 1); day = c["tang"] == 3; nen = np.nan_to_num(np.nanmedian(np.where(c["KE"][day] & (np.nan_to_num(tb13[day]) > 0), tb13[day], np.nan), 0), nan=1.0)
    s = np.where(np.nan_to_num(tb13) > 0, tb13, np.where(np.nan_to_num(tb0) > 0, tb0, nen[None])); m8 = truot(Yn, 8); F = [x / s for x in [lui(Yn, 1), lui(Yn, 2), lui(Yn, 3), lui(Yn, 4), truot(Yn, 4), m8, tb13, truot(Yn, 26), np.sqrt(np.maximum(truot(Yn ** 2, 8) - m8 ** 2, 0))]]
    F += [truot((Yn == 0).astype(float), 8), c["km1"], c["km4"], c["ke"], np.broadcast_to(c["tang"][:, None], Yn.shape), np.full(Yn.shape, j), np.log(s)]; return np.stack(F, -1).astype(np.float32), s
def bien_h(c, B, s, h, a, b, ML): t = np.arange(a, b); return np.concatenate([B[:, a:b], (c["Y"][:, t + h - 1 - 52] / s[:, a:b])[..., None].astype(np.float32), np.broadcast_to(ML[t + h - 1][None], (len(B), b - a, ML.shape[1]))], -1)
def sua(A, F, loai, E=None):                       # dự báo đáy sau hòa giải: F_b - (C W)_b' (C W C')^-1 (F_a - A F_b), C = [I, -A]; không lập ma trận W hay P
    a = len(A); d2 = np.ones(F.shape[0]) if loai == "OLS" else np.maximum(E.var(1), SD_SAN ** 2)
    if loai != "MinT-shrink": CWa, CWb = np.diag(d2[:a]), -A * d2[a:][None]
    else:                                          # W = D(λI + (1-λ)R)D + 1e-6 I với R = ZZ'/(T-1): hạng thấp; λ tính từ các tổng, không cần ma trận n × n
        E = E - E.mean(1, keepdims=True); T = E.shape[1]; sd = np.maximum(E.std(1, ddof=1), SD_SAN); Z = E / sd[:, None]; z2 = Z ** 2; R2 = ((Z.T @ Z) ** 2).sum() / (T - 1) ** 2 - ((z2.sum(1) / (T - 1)) ** 2).sum(); w2 = (z2.sum(0) ** 2).sum() - (z2 ** 2).sum()
        lam = np.clip(T / (T - 1) ** 3 * (w2 - T * ((T - 1) / T) ** 2 * R2) / R2, 0, 1); q = lam * sd ** 2 + 1e-6; DZ = sd[:, None] * Z; CDZ = (DZ[:a] - A @ DZ[a:]) * (1 - lam) / (T - 1); CWa, CWb = np.diag(q[:a]) + CDZ @ DZ[:a].T, -A * q[a:][None] + CDZ @ DZ[a:].T
    return F[a:] - CWb.T @ np.linalg.solve(CWa - CWb @ A.T, F[:a] - A @ F[a:])
def hoa_giai(A, Yn, F, on, GD, T0, H):             # F: H × nút × tuần. Trả về dict cách -> H × đáy × tuần; W của tuần trùng đoạn ước lượng lấy chéo theo khối 6 tuần
    m = A.shape[1]; F = F.copy(); F[:, -m:] *= on[None]; R = {x: np.zeros((H, m, F.shape[2]), np.float32) for x in CACH}
    for (r0, r1), (a, b) in GD.values():
        E = Yn[:, r0:r1] - F[0][:, r0 - T0:r1 - T0]; doan = ([(np.delete(E, np.arange(u - r0, u + 6 - r0), 1), u, u + 6) for u in range(a, r1, 6)] if a < r1 else []) + [(E, max(a, r1), b)]
        for e, u, v in doan:
            G = np.concatenate([F[h][:, u - T0:v - T0] for h in range(H)], 1); n = v - u
            for x in CACH:
                g = G[-m:] if x == "BU" else np.clip(sua(A, G, x, e), 0, None)
                for h in range(H): R[x][h, :, u - T0:v - T0] = g[:, h * n:(h + 1) * n] * (1 if x == "BU" else on[:, u - T0:v - T0])
    return R
def chay():
    t0 = time.time(); Y, KM, info, le = doc(); ML = lich(le); CAY, KE = dung_cay(Y, KM, info); print(f"{len(CAY)} cây, {sum(len(c['Y']) for c in CAY)} nút ({time.time() - t0:.0f} s)", flush=True)
    rng = np.random.default_rng(0); GOC = [bien_goc(c, j) for j, c in enumerate(CAY)]
    for t in (130, 170, 210):                      # phép thử rò rỉ: xáo trộn doanh số từ tuần t và khuyến mãi từ tuần t, đặc trưng và SES tại tuần t không được đổi
        Y2, K2 = Y.copy(), KM.copy(); Y2[:, t:] = rng.gamma(1, 50, Y2[:, t:].shape); K2[:, t:] = rng.random(K2[:, t:].shape); d = 0.0; T = max(m[0] for m in MOC if m[0] <= t)
        for j, (c, c2) in enumerate(zip(CAY, dung_cay(Y2, K2, info)[0])): A, s = GOC[j]; B, s2 = bien_goc(c2, j); d = max(d, np.nanmax(np.abs(A[:, t] - B[:, t])), np.nanmax(np.abs(s[:, t] / s2[:, t] - 1)), np.nanmax(np.abs(db_ses(c["Y"][:, :t + 1], T)[:, t] - db_ses(c2["Y"][:, :t + 1], T)[:, t]))) if len(c["Y"]) else d
        assert d < 1e-4, (t, d); print(f"  thử rò rỉ tuần {t}: sai khác lớn nhất {d:.1e}", flush=True)
    F = {"SES": [np.concatenate([np.repeat(db_ses(c["Y"], T)[None, :, a:b], H, 0) for T, a, b in MOC], 2) for c in CAY]} | {m: [np.zeros((H, len(c["Y"]), W - T0)) for c in CAY] for m in ("XGBoost", "LightGBM")}
    for T, a, b in MOC:
        for h in range(1, H + 1):
            t1 = time.time(); Xs, ys = [], []; e = T - h + 1
            for c, (B, s) in zip(CAY, GOC): k = (ok_nut(c, T)[:, 52 + h - 1:T] & ok_nut(c, W)[:, 52:e]).ravel(); X = bien_h(c, B, s, h, 52, e, ML); Xs.append(X.reshape(-1, X.shape[-1])[k]); ys.append(np.clip(c["Y"][:, 52 + h - 1:T] / s[:, 52:e], 0, 20).ravel()[k].astype(np.float32))
            Xs, ys = np.concatenate(Xs), np.concatenate(ys); XP = [bien_h(c, B, s, h, a, b, ML).reshape(-1, Xs.shape[1]) for c, (B, s) in zip(CAY, GOC)]
            for m, mo in (("XGBoost", xgb.XGBRegressor(**TS_XGB)), ("LightGBM", lgb.LGBMRegressor(**TS_LGB))):
                mo.fit(Xs, ys)
                for j, (c, (B, s)) in enumerate(zip(CAY, GOC)): F[m][j][h - 1][:, a - T0:b - T0] = np.clip(mo.predict(XP[j]).reshape(len(B), -1), 0, None) * s[:, a:b]
            print(f"Học tới tuần {T - 1}, h = {h}: {len(ys):,} dòng, {time.time() - t1:.0f} s", flush=True); del Xs, ys, XP
    N = len(Y); dong = np.cumsum([0] + [c["nb"] for c in CAY]); BOT = {f"{m}|{x}": np.zeros((H, N, W - T0), np.float32) for m in F for x in CACH}
    for j, c in enumerate(CAY):
        on = KE[c["rows"], T0:].astype(float)
        for m in F:
            R = hoa_giai(c["A"].astype(float), c["Y"], F[m][j], on, GD, T0, H)
            for x in CACH: BOT[f"{m}|{x}"][:, dong[j]:dong[j + 1]] = R[x]
        print(f"  {c['nhom']}: hòa giải {len(c['Y'])} nút ({time.time() - t0:.0f} s)", flush=True)
    r = np.concatenate([c["rows"] for c in CAY]); np.savez(FILE_F, YB=Y[r].astype(np.float32), KE=KE[r], ITEM=np.array([f"{n}_{i}" for n, i in zip(info["nhom"].to_numpy()[r], info["hang"].to_numpy()[r])]), STORE=info["cua"].to_numpy()[r], DEPT=info["nhom"].to_numpy()[r].astype(str), **BOT); print(f"XONG {time.time() - t0:.0f} s", flush=True)
if __name__ == "__main__": chay()
