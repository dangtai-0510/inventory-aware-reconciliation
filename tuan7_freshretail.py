"""Tuần 7: kiểm định bổ sung trên FreshRetailNet-50K (Dingdong, giấy phép CC BY 4.0). Kế hoạch: tuan7_khoa_freshretail.md.
Cần data/freshretail/train.parquet và eval.parquet. Chạy: python tuan7_freshretail.py A   hoặc   python tuan7_freshretail.py B   hoặc   python tuan7_freshretail.py A2 (kiểm tra lại A theo góp ý của thầy)"""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
D = os.path.join("data", "freshretail"); RA = os.path.join("data", "ket_qua_tuan7"); os.makedirs(RA, exist_ok=True); N, G = 50000, slice(6, 22); t0 = time.time(); BS = 5000
def doc(cot):                                      # ghép train và eval thành ma trận chuỗi × ngày (97 ngày)
    d = pd.concat([pd.read_parquet(os.path.join(D, f + ".parquet"), columns=["store_id", "product_id", "dt"] + cot) for f in ("train", "eval")], ignore_index=True)
    d["i"] = d.groupby(["store_id", "product_id"], sort=True).ngroup(); d["t"] = pd.factorize(d["dt"], sort=True)[0]; assert d["i"].nunique() == N and len(d) == N * 97; return d.sort_values(["i", "t"], kind="stable")
def boot(tu, mau, cum):                            # tỷ số tổng tu / tổng mau, bootstrap theo cụm sản phẩm
    u, k = np.unique(cum, return_inverse=True); a, b = np.bincount(k, tu, len(u)), np.bincount(k, mau, len(u)); W = np.random.default_rng(2026).multinomial(len(u), np.ones(len(u)) / len(u), size=BS); return a.sum() / b.sum(), (W @ a) / (W @ b)
f3 = lambda p, b: f"{p:+.1f} [{np.quantile(b, .025):.1f}; {np.quantile(b, .975):.1f}]"
def kiem_dinh_A():
    d = doc(["management_group_id", "sale_amount", "stock_hour6_22_cnt"]); d = d[d["t"] < 90]; sp = d["product_id"].to_numpy()[::90]; nh = pd.factorize(d["management_group_id"].to_numpy()[::90])[0]; vt = d["i"].to_numpy() * 90 + d["t"].to_numpy(); goc = d.index.to_numpy(); del d
    S, H = np.zeros((N * 90, 16), np.float32), np.zeros((N * 90, 16), bool); dich = np.empty(N * 90, np.int64); dich[goc] = vt; q = 0
    for b in pq.ParquetFile(os.path.join(D, "train.parquet")).iter_batches(batch_size=250000, columns=["hours_sale", "hours_stock_status"]): n = len(b); r = dich[q:q + n]; S[r] = b.column(0).flatten().to_numpy().reshape(n, 24)[:, G]; H[r] = b.column(1).flatten().to_numpy().reshape(n, 24)[:, G] == 1; q += n
    S, H = S.reshape(N, 90, 16), H.reshape(N, 90, 16); du = ~H.any(2); print(f"đọc xong {time.time() - t0:.0f} s; ngày đủ hàng {100 * du.mean():.1f}%, ngày hết hàng cả 16 giờ {100 * H.all(2).mean():.1f}%")
    tb = (S.sum(2) * du).sum(1) / np.maximum(du.sum(1), 1); P = np.stack([(S[nh == g] * du[nh == g][..., None]).sum((0, 1)) for g in range(nh.max() + 1)]); P /= P.sum(1, keepdims=True); con = ~H
    ky = np.einsum("ith,ih->it", con, P[nh]) * tb[:, None]; ban = (S * con).sum(2); het = H.any(2) & (con.sum(2) >= 4); ok = (du.sum(1) >= 14) & (het.sum(1) >= 5) & (tb > 0); print(f"{ok.sum():,} chuỗi đủ điều kiện, {len(np.unique(sp[ok]))} sản phẩm")
    p, b = boot(((ban * het).sum(1))[ok], ((ky * het).sum(1))[ok], sp[ok]); x = 100 * (p - 1); bx = 100 * (b - 1)          # ngày đủ hàng có nhịp bán đúng bằng 1 theo cách dựng
    print("A1. Nhịp bán ngày hết hàng so với ngày đủ hàng (%):", f3(x, bx), "->", "ĐẠT" if np.quantile(bx, .025) > 0 else "KHÔNG ĐẠT")
    dau = np.where(H.any(2), H.argmax(2), 16); kq = [dict(kiem_dinh="A1", nhom="mọi ngày hết hàng", gia_tri=x, thap=np.quantile(bx, .025), cao=np.quantile(bx, .975))]
    for ten, m in {"hết hàng từ lúc mở cửa": het & (dau == 0), "sáng còn hàng, hết trước 14 giờ": het & (dau > 0) & (dau < 8), "hết từ 14 giờ trở đi": het & (dau >= 8)}.items(): p, b = boot((ban * m).sum(1)[ok], (ky * m).sum(1)[ok], sp[ok]); print(f"   {ten}: {f3(100 * (p - 1), 100 * (b - 1))}  ({100 * m[ok].sum() / het[ok].sum():.0f}% số ngày hết hàng)"); kq.append(dict(kiem_dinh="A1", nhom=ten, gia_tri=100 * (p - 1), thap=100 * (np.quantile(b, .025) - 1), cao=100 * (np.quantile(b, .975) - 1)))
    o2 = (du.sum(1) >= 14) & (tb > 0); mat = np.einsum("ith,ih->it", H, P[nh]) * tb[:, None]; w = np.arange(84) // 7; ww = lambda A: np.stack([A[:, w == j].sum(1) for j in range(12)], 1); m_, b_ = ww(mat[o2][:, :84]), ww(S.sum(2)[o2][:, :84]); print(f"Ước lượng doanh số bị mất: {100 * mat[o2].sum() / (mat[o2].sum() + S[o2].sum()):.1f}% nhu cầu; số tuần có ít nhất một giờ hết hàng: {100 * (ww(H.any(2)[o2][:, :84]) > 0).mean():.0f}%; số tuần mất từ 10% nhu cầu trở lên: {100 * (m_ >= 0.1 * (m_ + b_)).mean():.0f}%, từ 30% trở lên: {100 * (m_ >= 0.3 * (m_ + b_)).mean():.0f}%"); kq.append(dict(kiem_dinh="A2", nhom="doanh số bị mất (% nhu cầu)", gia_tri=100 * mat[o2].sum() / (mat[o2].sum() + S[o2].sum())))
    pd.DataFrame(kq).to_csv(os.path.join(RA, "freshretail_A.csv"), index=False, encoding="utf-8-sig"); print(f"XONG A {time.time() - t0:.0f} s")
def kiem_dinh_A2():                                # ghép cùng chuỗi, cùng giờ, cùng loại ngày, cùng tình trạng khuyến mãi
    d = doc(["sale_amount", "discount", "activity_flag", "holiday_flag"]); d = d[d["t"] < 90]; sp = d["product_id"].to_numpy()[::90]; goc = d.index.to_numpy(); dich = np.empty(N * 90, np.int64); dich[goc] = d["i"].to_numpy() * 90 + d["t"].to_numpy(); M = lambda c: d[c].to_numpy().reshape(N, 90); km = (M("discount") < 0.999) | (M("activity_flag") == 1); le = M("holiday_flag") == 1; cn = np.broadcast_to(pd.to_datetime(np.sort(d["dt"].unique())).dayofweek.to_numpy() >= 5, (N, 90)); le = le & ~cn; del d      # cờ holiday_flag gồm cả cuối tuần: chỉ bỏ ngày lễ rơi vào ngày thường
    S, H = np.zeros((N * 90, 16), np.float32), np.zeros((N * 90, 16), bool); q = 0
    for b in pq.ParquetFile(os.path.join(D, "train.parquet")).iter_batches(batch_size=250000, columns=["hours_sale", "hours_stock_status"]): n = len(b); r = dich[q:q + n]; S[r] = b.column(0).flatten().to_numpy().reshape(n, 24)[:, G]; H[r] = b.column(1).flatten().to_numpy().reshape(n, 24)[:, G] == 1; q += n
    S, H = S.reshape(N, 90, 16), H.reshape(N, 90, 16); con = ~H; co = H.any(2); dau = np.where(co, H.argmax(2), 16); kq = []
    print(f"khuyến mãi: {100 * km[~co].mean():.0f}% số ngày đủ hàng, {100 * km[co].mean():.0f}% số ngày hết hàng; cuối tuần: {100 * cn[~co].mean():.0f}% và {100 * cn[co].mean():.0f}%; ngày lễ rơi vào ngày thường {100 * le.mean():.0f}%")
    def ghep(phan):                                # phan: danh sách ô (mặt nạ chuỗi × ngày). Trả về kỳ vọng từng giờ = trung bình ngày đủ hàng cùng ô
        K, C = np.zeros((N, 90, 16), np.float32), np.zeros((N, 90), bool)
        for o in phan: m = o & ~co & ~le; n = m.sum(1); tb = np.einsum("it,ith->ih", m.astype(np.float32), S) / np.maximum(n, 1)[:, None]; x = o & co & ~le & (n >= 3)[:, None]; K += x[..., None] * tb[:, None]; C |= x
        return K, C
    o4 = [(cn == a) & (km == b) for a in (False, True) for b in (False, True)]; CACH = {"cùng chuỗi, cùng giờ": [np.ones((N, 90), bool)], "+ cùng loại ngày": [cn, ~cn], "+ cùng khuyến mãi (A3)": o4}
    nhom = {"mọi ngày hết hàng": co & (con.sum(2) >= 4), "hết từ lúc mở cửa": (dau == 0) & (con.sum(2) >= 4), "hết trước 14 giờ": co & (dau > 0) & (dau < 8) & (con.sum(2) >= 4), "hết từ 14 giờ trở đi": co & (dau >= 8)}
    def in_(ten, nh, tu, mau): p, b = boot(tu.astype(float), mau.astype(float), sp); print(f"  {nh}: {f3(100 * (p - 1), 100 * (b - 1))}"); kq.append(dict(cach=ten, nhom=nh, gia_tri=100 * (p - 1), thap=100 * (np.quantile(b, .025) - 1), cao=100 * (np.quantile(b, .975) - 1)))
    for ten, o in CACH.items():
        K, C = ghep(o); print(ten, f"(ghép được {100 * (C & nhom['mọi ngày hết hàng']).sum() / nhom['mọi ngày hết hàng'].sum():.0f}% số ngày hết hàng)")
        for nh, m in nhom.items(): z = (m & C)[..., None] & con; in_(ten, nh, (S * z).sum((1, 2)), (K * z).sum((1, 2)))
    z = (nhom["hết từ 14 giờ trở đi"] & C)[..., None] & con & (np.arange(16) < 4); print("A4. Khung cố định 6–10 giờ, ngày hết hàng từ 14 giờ trở đi"); in_("A4: khung 6–10 giờ, ghép như A3", "hết từ 14 giờ trở đi", (S * z).sum((1, 2)), (K * z).sum((1, 2)))
    m = nhom["hết từ lúc mở cửa"] & C; dv = np.where(m, con.argmax(2), -1); print(f"A5. Hết từ lúc mở cửa: {m.sum():,} ngày; giờ có hàng lại (trung vị) {np.median(dv[m]) + 6:.0f} giờ; doanh số ghi trong giờ bị đánh dấu hết hàng chiếm {100 * (S * (m[..., None] & H)).sum() / (S * m[..., None]).sum():.1f}% doanh số của các ngày này")
    z = m[..., None] & con & (np.arange(16)[None, None] != dv[..., None]); in_("A5: bỏ giờ đầu sau khi có hàng", "hết từ lúc mở cửa", (S * z).sum((1, 2)), (K * z).sum((1, 2)))
    sc = nhom["mọi ngày hết hàng"] & C; print(f"Để tránh hiểu nhầm – doanh số quan sát được cả ngày của ngày hết hàng so với ngày đủ hàng ghép cùng ô: {100 * (S * sc[..., None]).sum() / (K * sc[..., None]).sum() - 100:+.1f}%")
    pd.DataFrame(kq).to_csv(os.path.join(RA, "freshretail_A_kiem_tra_lai.csv"), index=False, encoding="utf-8-sig"); print(f"XONG A2 {time.time() - t0:.0f} s")
def kiem_dinh_B():
    import xgboost as xgb
    TS = dict(n_estimators=500, learning_rate=0.05, max_depth=8, min_child_weight=50, subsample=0.8, colsample_bytree=0.8, tree_method="hist", n_jobs=2, random_state=0)
    d = doc(["management_group_id", "sale_amount", "stock_hour6_22_cnt", "discount", "activity_flag", "holiday_flag"]); M = lambda c: d[c].to_numpy(np.float32).reshape(N, 97); Y, DU, GG, KM, LE = M("sale_amount"), M("stock_hour6_22_cnt") == 0, M("discount"), M("activity_flag"), M("holiday_flag"); sp = d["product_id"].to_numpy()[::97]; nh = pd.factorize(d["management_group_id"].to_numpy()[::97])[0]; dow = pd.to_datetime(np.sort(d["dt"].unique())).dayofweek.to_numpy(); del d
    c = np.cumsum(np.c_[np.zeros(N), Y], 1); tb = lambda t, k: (c[:, t] - c[:, t - k]) / k; r = {}
    def bien(t, h):                                # đứng cuối ngày t-1, dự báo ngày t+h-1; giảm giá, khuyến mãi, ngày lễ của ngày đích đã biết trước
        s = np.where(tb(t, 28) > 0, tb(t, 28), np.where(c[:, t] > 0, c[:, t] / t, 0.1)); u = t + h - 1; same = [u - 7 * j for j in range(1, 6) if u - 7 * j < t][:3]
        F = [Y[:, t - 1 - j] / s for j in range(7)] + [Y[:, v] / s for v in same] + [tb(t, 7) / s, tb(t, 14) / s, (Y[:, t - 28:t] == 0).mean(1), Y[:, t - 14:t].std(1) / s, GG[:, u], GG[:, t - 7:t].mean(1), KM[:, u], LE[:, u], np.full(N, dow[u]), nh, np.log(s)]; return np.stack(F, 1).astype(np.float32), s
    for T in (76, 83, 90):
        he = np.stack([[Y[nh == g][:, :T][:, dow[:T] == k].mean() / Y[nh == g][:, :T].mean() for k in range(7)] for g in range(nh.max() + 1)]); Z = Y[:, :T] / he[nh][:, dow[:T]]; ses, sai = [], []
        for al in (0.05, 0.1, 0.2, 0.3, 0.5):
            l = Z[:, :7].mean(1); e = np.zeros(N)
            for t in range(1, T): l = al * Z[:, t - 1] + (1 - al) * l if t > 1 else l; e += (Z[:, t] - l) ** 2 if t >= 28 else 0
            ses.append(al * Z[:, T - 1] + (1 - al) * l); sai.append(e)
        l = np.stack(ses)[np.argmin(sai, 0), np.arange(N)]
        for h in range(1, 8):
            X, y = [], []
            for t in range(T - h, 41, -2): F, s = bien(t, h); X.append(F); y.append(np.clip(Y[:, t + h - 1] / s, 0, 20))      # đích mới nhất là ngày T-1
            mo = xgb.XGBRegressor(**TS).fit(np.concatenate(X), np.concatenate(y)); F, s = bien(T, h); u = T + h - 1; r[u] = dict(SES=np.clip(l * he[nh, dow[u]], 0, None), XGBoost=np.clip(mo.predict(F), 0, None) * s); print(f"mốc {T} h={h}: {time.time() - t0:.0f} s", flush=True)
    ng = sorted(r); y = Y[:, ng]; du = DU[:, ng]; P = {m: np.stack([r[u][m] for u in ng], 1) for m in ("SES", "XGBoost")}; kq = []
    for ten, m in {"mọi ngày": np.ones_like(du), "ngày đủ hàng": du, "ngày có hết hàng": ~du}.items():
        e = {k: (np.abs(y - P[k]) * m).sum(1) for k in P}; q, b = boot(e["XGBoost"], e["SES"], sp); mau = (y * m).sum(); g = 100 * (q - 1); gb = 100 * (b - 1); bi = {k: boot(((P[k] - y) * m).sum(1), (y * m).sum(1), sp) for k in P}
        print(f"{ten} ({100 * m.mean():.0f}% số ngày): sai số SES {100 * e['SES'].sum() / mau:.1f}%, XGBoost {100 * e['XGBoost'].sum() / mau:.1f}%; XGBoost so với SES {f3(g, gb)}%; bias SES {f3(100 * bi['SES'][0], 100 * bi['SES'][1])}%, XGBoost {f3(100 * bi['XGBoost'][0], 100 * bi['XGBoost'][1])}%"); kq.append(dict(tap=ten, ty_le_ngay=100 * m.mean(), sai_so_SES=100 * e["SES"].sum() / mau, sai_so_XGBoost=100 * e["XGBoost"].sum() / mau, chenh=g, thap=np.quantile(gb, .025), cao=np.quantile(gb, .975), bias_SES=100 * bi["SES"][0], bias_XGBoost=100 * bi["XGBoost"][0]))
    K = pd.DataFrame(kq).set_index("tap"); print("B1:", "ĐẠT" if K.loc["ngày đủ hàng", "cao"] < 0 else "KHÔNG ĐẠT", "| B2:", "ĐẠT" if np.sign(K.loc["mọi ngày", "chenh"]) == np.sign(K.loc["ngày đủ hàng", "chenh"]) else "KHÔNG ĐẠT"); K.to_csv(os.path.join(RA, "freshretail_B.csv"), encoding="utf-8-sig"); print(f"XONG B {time.time() - t0:.0f} s")
if __name__ == "__main__": {"A": kiem_dinh_A, "A2": kiem_dinh_A2, "B": kiem_dinh_B}[sys.argv[1]]()
