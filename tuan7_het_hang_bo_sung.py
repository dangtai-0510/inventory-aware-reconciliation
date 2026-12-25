"""Tuần 7: phép thử hết hàng trên Favorita và VN2, cùng cách làm với tuan7_het_hang.py (M5).
Cách chạy: python tuan7_het_hang_bo_sung.py Favorita    hoặc    python tuan7_het_hang_bo_sung.py VN2
Kết quả: data/tam_het_hang_tuan7_<bộ>_<mức>.npz với mức 0, 5, 10, 20 (% tuần bị hụt). Kế hoạch: tuan7_khoa_het_hang.md."""
import os, sys, glob, re, time
import numpy as np, pandas as pd, numba as nb, xgboost as xgb
BO = sys.argv[1]; MUC = (0, 5, 10, 20); FILE = lambda q: os.path.join("data", f"tam_het_hang_tuan7_{BO}_{q}.npz"); T_ = time.time()
@nb.njit(parallel=True)
def kho_gia_lap(D, KE, c, cua=13):                 # giống tuan7_het_hang.py: chờ 1 tuần, S = c × 2 × trung bình 13 tuần trước, ít nhất 1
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
            if m < 4: continue
            if ton < 0: ton = S; ong = 0.0
            ton += ong; ong = max(S - ton, 0.0); b = min(ton, D[i, t]); ton -= b; B[i, t] = b
    return B
def tao_hut(D, KE, muc):
    if muc == 0: return D.copy()
    a, b = 0.2, 8.0
    for _ in range(30):
        c = (a + b) / 2; B = kho_gia_lap(D, KE, c); p = 100 * ((B < D) & KE).sum() / KE.sum()
        if p > muc: a = c
        else: b = c
    print(f"{BO} mức {muc}%: c = {c:.2f}; tuần đang bán bị hụt {p:.1f}%; lượng bán bị mất {100 * (1 - B.sum() / D.sum()):.1f}%", flush=True); return B
if BO == "Favorita":
    import tuan7_favorita_du_bao as F7
    D, KM, info, le = F7.doc(); ML = F7.lich(le); KB = F7.dang_ban(D); T0, H, W, MOC = F7.T0, F7.H, F7.W, F7.MOC
    for q in MUC:
        if os.path.exists(FILE(q)): continue
        Y = tao_hut(D, KB, q); CAY, KE = F7.dung_cay(Y, KM, info); FN = {"MA4": [np.repeat(np.nan_to_num(F7.truot(c["Y"], 4))[None, :, T0:], H, 0) for c in CAY]}
        if q:                                      # mức 0: SES và XGBoost đã có trong tam_favorita_tuan7.npz
            FN["SES"] = [np.concatenate([np.repeat(F7.db_ses(c["Y"], T)[None, :, a:b], H, 0) for T, a, b in MOC], 2) for c in CAY]; FN["XGBoost"] = [np.zeros((H, len(c["Y"]), W - T0)) for c in CAY]; GOC = [F7.bien_goc(c, j) for j, c in enumerate(CAY)]
            for T, a, b in MOC:
                for h in range(1, H + 1):
                    t1 = time.time(); Xs, ys = [], []; e = T - h + 1
                    for c, (B, s) in zip(CAY, GOC): k = (F7.ok_nut(c, T)[:, 52 + h - 1:T] & F7.ok_nut(c, W)[:, 52:e]).ravel(); X = F7.bien_h(c, B, s, h, 52, e, ML); Xs.append(X.reshape(-1, X.shape[-1])[k]); ys.append(np.clip(c["Y"][:, 52 + h - 1:T] / s[:, 52:e], 0, 20).ravel()[k].astype(np.float32))
                    mo = xgb.XGBRegressor(**F7.TS_XGB).fit(np.concatenate(Xs), np.concatenate(ys)); del Xs, ys, X
                    for j, (c, (B, s)) in enumerate(zip(CAY, GOC)): X = F7.bien_h(c, B, s, h, a, b, ML); FN["XGBoost"][j][h - 1][:, a - T0:b - T0] = np.clip(mo.predict(X.reshape(-1, X.shape[-1])).reshape(len(B), -1), 0, None) * s[:, a:b]
                    print(f"  T={T} h={h}: {time.time() - t1:.0f} s", flush=True)
        dong = np.cumsum([0] + [c["nb"] for c in CAY]); BOT = {f"{m}|{x}": np.zeros((H, len(D), W - T0), np.float32) for m in FN for x in F7.CACH}
        for j, c in enumerate(CAY):
            on = KE[c["rows"], T0:].astype(float)
            for m in FN:
                R = F7.hoa_giai(c["A"].astype(float), c["Y"], FN[m][j], on, F7.GD, T0, H)
                for x in F7.CACH: BOT[f"{m}|{x}"][:, dong[j]:dong[j + 1]] = R[x]
        r = np.concatenate([c["rows"] for c in CAY]); np.savez(FILE(q), YQ=Y[r].astype(np.float32), item=np.array([f"{n}_{i}" for n, i in zip(info["nhom"].to_numpy()[r], info["hang"].to_numpy()[r])]), store=info["cua"].to_numpy()[r], **BOT); print("đã lưu", FILE(q), f"({time.time() - T_:.0f} s)", flush=True)
else:
    doc = lambda mau: pd.read_csv([f for f in glob.glob(os.path.join("data", "vn2", "*.csv")) if re.search(mau, os.path.basename(f))][0]).set_index(["Store", "Product"])
    SA = doc("Week.8.*Sales"); CO = doc("In.Stock").astype(bool); MA = doc("Master").loc[SA.index]; BD_ = doc("Initial"); CO = CO.loc[SA.index, SA.columns]
    Y0 = SA.to_numpy(float); CON = CO.to_numpy(); N, W = Y0.shape; H = 3; T0 = 25; ngay = pd.to_datetime(SA.columns); FILE_V = os.path.join("data", "tam_vn2_tuan7.npz")
    MOC = [(25, 25, 61), (61, 61, 113), (113, 113, 165)]; T_CT = 157          # T_CT: tuần đặt đơn 1 của luật chính thức (15/4/2024); mô hình học lại tới 8/4/2024
    D = Y0; BO_DAU = 8; CACH = ["BU", "OLS", "WLS", "MinT-shrink"]; SD_SAN = 0.5
    TS_XGB = dict(n_estimators=500, learning_rate=0.05, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0)
    def truot(A, k): c = np.cumsum(np.c_[np.zeros(len(A)), A], 1); B = np.full(A.shape, np.nan); B[:, k:] = (c[:, k:-1] - c[:, :-k - 1]) / k; return B
    def lui(A, k): B = np.full(A.shape, np.nan); B[:, k:] = A[:, :-k]; return B
    def db_ses(Yn, T, luoi=(0.05, 0.1, 0.2, 0.3, 0.5)):
        Fs = np.zeros((len(luoi),) + Yn.shape)
        for j, al in enumerate(luoi):
            l = Yn[:, :4].mean(1)
            for t in range(1, W): l = al * Yn[:, t - 1] + (1 - al) * l if t > 1 else l; Fs[j, :, t] = l
        return Fs[((Fs[:, :, BO_DAU:T] - Yn[None, :, BO_DAU:T]) ** 2).mean(2).argmin(0), np.arange(len(Yn))]
    def W_shrink(E):
        E = E - E.mean(1, keepdims=True); T = E.shape[1]; sd = np.maximum(E.std(1, ddof=1), SD_SAN); Z = E / sd[:, None]; R = Z @ Z.T / (T - 1); w2 = (Z ** 2) @ (Z ** 2).T
        v = T / (T - 1) ** 3 * (w2 - T * (R * (T - 1) / T) ** 2); off = ~np.eye(len(E), dtype=bool); lam = np.clip(v[off].sum() / (R[off] ** 2).sum(), 0, 1); return (lam * np.eye(len(E)) + (1 - lam) * R) * np.outer(sd, sd)
    def ma_tran_P(S, m, Wm): n = len(S); a = n - m; A = S[:a]; C = np.c_[np.eye(a), -A]; CW = Wm[:a] - A @ Wm[a:]; P = -CW[:, a:].T @ np.linalg.solve(CW[:, :a] - CW[:, a:] @ A.T, C); P[:, a:] += np.eye(m); return P
    for q in MUC:
        Y0 = tao_hut(D, np.ones(D.shape, bool), q)
        # Tuần hết hàng: doanh số thấp hơn nhu cầu. Lịch sử cho mô hình thay bằng trung bình 8 tuần còn hàng gần nhất nếu cao hơn (chỉ dùng quá khứ). Mô phỏng vẫn dùng doanh số gốc như luật cuộc thi
        Y1 = Y0.copy()
        for i in range(N):
            for t in range(1, W):
                if not CON[i, t]:
                    u = np.where(CON[i, max(0, t - 26):t])[0][-8:] + max(0, t - 26)
                    if len(u): Y1[i, t] = max(Y0[i, t], Y0[i, u].mean())
        tn = np.r_[ngay.isocalendar().week.to_numpy(), (ngay[-1] + pd.to_timedelta(7 * np.arange(1, H), "D")).isocalendar().week.to_numpy()].astype(float); thang = np.r_[ngay.month, (ngay[-1] + pd.to_timedelta(7 * np.arange(1, H), "D")).month].astype(float)
        ML = np.c_[np.sin(2 * np.pi * tn / 52.18), np.cos(2 * np.pi * tn / 52.18), thang].astype(np.float32); TUAN_NAM = np.minimum(tn.astype(int), 52) - 1
        # Cây: toàn chuỗi -> ngành hàng (Department) -> sản phẩm -> sản phẩm × cửa hàng
        sp, ng = MA.index.get_level_values("Product").to_numpy(), MA["Department"].to_numpy(); us, un = np.unique(sp), np.unique(ng); S = np.vstack([np.ones((1, N)), un[:, None] == ng[None], us[:, None] == sp[None], np.eye(N)]).astype(float); TANG = np.repeat([0, 1, 2, 3], [1, len(un), len(us), N]); NN = len(S); Yn = S @ Y1; OKN = np.vstack([np.ones((NN - N, W), bool), CON])
        T_MIN = 25; ML_ng = np.r_[-1, un, [ng[sp == u][0] for u in us], ng].astype(float); DD = np.r_[np.full(NN - N, -1), MA["StoreFormat"].to_numpy()].astype(float)
        tb13 = truot(Yn, 13); tb0 = lui(np.cumsum(Yn, 1) / np.arange(1, W + 1), 1); SC = np.where(np.nan_to_num(tb13) > 0, tb13, np.where(np.nan_to_num(tb0) > 0, tb0, 1.0)); m8 = truot(Yn, 8)
        GOC = np.stack([x / SC for x in [lui(Yn, 1), lui(Yn, 2), lui(Yn, 3), lui(Yn, 4), truot(Yn, 4), m8, tb13, truot(Yn, 26), np.sqrt(np.maximum(truot(Yn ** 2, 8) - m8 ** 2, 0))]] + [truot((Yn == 0).astype(float), 8), lui(OKN.astype(float), 1), np.broadcast_to(TANG[:, None], Yn.shape), np.broadcast_to(ML_ng[:, None], Yn.shape), np.broadcast_to(DD[:, None], Yn.shape), np.log(SC)], -1).astype(np.float32)
        Y52 = np.full((NN, W + H), np.nan); Y52[:, 52:] = Yn[:, :W + H - 52]
        def bien_h(h, a, b, r=slice(None)): t = np.arange(a, b); return np.concatenate([GOC[r, a:b], (Y52[r][:, t + h - 1] / SC[r, a:b])[..., None].astype(np.float32), np.broadcast_to(ML[t + h - 1][None], (GOC[r].shape[0], b - a, 3))], -1)
        P_OLS = ma_tran_P(S, N, np.eye(NN)); LP = lambda E: {"OLS": P_OLS, "WLS": ma_tran_P(S, N, np.diag(np.maximum(E.var(1), SD_SAN ** 2))), "MinT-shrink": ma_tran_P(S, N, W_shrink(E) + 1e-6 * np.eye(NN))}
        FN = {"MA4": np.repeat(truot(Yn, 4)[None, :, T0:], H, 0), "SES": np.concatenate([np.repeat(db_ses(Yn, T)[None, :, a:b], H, 0) for T, a, b in MOC], 2), "XGBoost": np.zeros((H, NN, W - T0))}
        for T, a, b in MOC:
            for h in range(1, H + 1):
                e = T - h + 1; k = OKN[:, 13 + h - 1:T].ravel(); X = bien_h(h, 13, e); mo = xgb.XGBRegressor(**TS_XGB).fit(X.reshape(-1, X.shape[-1])[k], np.clip(Yn[:, 13 + h - 1:T] / SC[:, 13:e], 0, 20).ravel()[k].astype(np.float32)); X = bien_h(h, a, b); FN["XGBoost"][h - 1][:, a - T0:b - T0] = np.clip(mo.predict(X.reshape(-1, X.shape[-1])).reshape(NN, -1), 0, None) * SC[:, a:b]
        BOT = {}
        for m, F in FN.items():
            E1, E2 = Yn[:, 25:61] - F[0][:, 0:36], Yn[:, 61:113] - F[0][:, 36:88]; doan = [(LP(np.delete(E1, np.arange(u, u + 6), 1)), u, u + 6) for u in range(0, 36, 6)] + [(LP(E1), 36, 88), (LP(E2), 88, W - T0)]
            for x in CACH: BOT[f"{m}|{x}"] = np.stack([F[h][-N:] if x == "BU" else np.concatenate([np.clip(P[x] @ F[h][:, u:v], 0, None) for P, u, v in doan], 1) for h in range(H)]).astype(np.float32)
        np.savez(FILE(q), YB=D, YQ=Y0, item=np.array([f"SP_{p}" for p in sp]), store=MA.index.get_level_values("Store").to_numpy().astype(str), **BOT); print("đã lưu", FILE(q), f"({time.time() - T_:.0f} s)", flush=True)
print("XONG", BO)
