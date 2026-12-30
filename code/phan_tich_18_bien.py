# -*- coding: utf-8 -*-
"""
phan_tich_18_bien.py - Bộ dữ liệu thứ nhất (sở thích, Young People Survey): tính từng bước bằng ma trận số.

Ba lựa chọn chính:
  1. Bỏ dần biến có phương sai chung nhỏ nhất cho tới khi MỌI biến còn lại có h_i^2 >= 0.50
     (6 nhân tố giải thích ít nhất một nửa phương sai của từng biến). Từ 32 còn 18 biến.
  2. Nghiệm chính là phương pháp thành phần chính (PC); ML chỉ để đối chiếu.
  3. Varimax làm theo từng cặp trục (Kaiser 1958): 15 cặp mỗi vòng, góc xoay có công thức,
     nên in ra được từng góc. Kết quả được so với varimax bằng SVD trong fa_core.py.

Chạy:  python code/phan_tich_18_bien.py
Ghi :  results/ket_qua_18_bien.json, results/ma_tran_18_bien/*.csv, results/tables/s18_*.tex
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bien import COLS, VI
from fa_core import (standardize, corr, eig_desc, bartlett_sphericity, kmo, mahalanobis_sq,
                     parallel_analysis, pc_factor, ml_factor, residual, rmsr, varimax,
                     varimax_criterion, xoay_tung_cap, promax, order_and_sign, scores_ols, match_factors,
                     ml_lr_test, tuong_quan_da_chuoi)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / 'results' / 'ma_tran_18_bien'
TAB = ROOT / 'results' / 'tables'
CSV.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

M, H2_MIN, CUT = 6, 0.50, 0.40
NGAN = {'Celebrities': 'Người nổi tiếng', 'Adrenaline sports': 'TT mạo hiểm', 'Active sport': 'TT thi đấu',
        'Science and technology': 'KH - công nghệ', 'Economy Management': 'Kinh tế - quản lý',
        'Countryside, outdoors': 'HĐ ngoài trời', 'Passive sport': 'TT giải trí',
        'Fun with friends': 'Giao lưu bạn bè'}
TEN = {v: NGAN.get(v, VI[v]) for v in COLS}
MOC = {'Art exhibitions': 'arts', 'Biology': 'bio', 'Politics': 'social', 'Mathematics': 'tech',
       'Adrenaline sports': 'sport', 'Shopping': 'consumer'}
TEN_NT = {'arts': 'Nghệ thuật', 'bio': 'Y sinh', 'social': 'Xã hội', 'tech': 'Toán - Tin',
          'sport': 'Thể thao', 'consumer': 'Mua sắm'}
KQ = {}


def kiem(ten, dung):
    if not dung:
        raise SystemExit(f'DỪNG: sai ở phép kiểm "{ten}"')
    print('đạt:', ten)


# =============================================================== 0. Mẫu
df = pd.read_csv(ROOT / 'data' / 'responses.csv')
X32 = df[COLS].dropna()
X32 = X32[X32.std(axis=1, ddof=0) > 0]
n = len(X32)
kiem('n = 884', n == 884)

# =============================================================== 1. Chọn biến


def bo_dan(X, dung_khi):
    """Mỗi bước: tính nghiệm PC với m = 6, bỏ biến có h_i^2 nhỏ nhất; dừng khi dung_khi(h2 nhỏ nhất)."""
    S, buoc = list(COLS), []
    while True:
        R_ = corr(X[S])
        _, psi_, lam_ = pc_factor(R_, M)
        h_ = 1 - psi_
        i = int(h_.argmin())
        buoc.append(dict(p=len(S), tl=lam_[:M].sum() / len(S) * 100, bien=S[i], h2=h_[i],
                         kaiser=int((lam_ > 1).sum()), kmo=kmo(R_)[0], tuyet_doi=lam_[:M].sum()))
        if dung_khi(h_[i], buoc[-1]['tl']):
            return S, buoc
        S.pop(i)


S, buoc = bo_dan(X32, lambda h, tl: h >= H2_MIN)
S70, buoc70 = bo_dan(X32, lambda h, tl: tl >= 70)
p = len(S)
lam32 = eig_desc(corr(X32))[0]
cum32 = np.cumsum(lam32) / 32 * 100
pa32 = parallel_analysis(n, 32, reps=1000)[0]
KQ['chon_bien'] = dict(buoc=buoc, buoc70=buoc70, S=S, S70=S70, lam32=lam32.tolist(), cum32=cum32.tolist(),
                       m70_32=int((cum32 < 70).sum() + 1), pa32=pa32.tolist(),
                       m_pa32=int((lam32 > pa32).cumprod().sum()))
print(f'giữ {p} biến: {[TEN[v] for v in S]}')

# =============================================================== 2. X, Z, R
X = X32[S].astype(float)
Z = standardize(X)
R = corr(X)
tb, sd = X.mean().values, X.std(ddof=1).values
KQ['X'] = dict(tb=tb.tolist(), sd=sd.tolist(), nam_nguoi=X.iloc[:5].values.tolist(),
               Z=np.asarray(Z)[:5].tolist())
iu = np.triu_indices(p, 1)
KQ['R'] = dict(R=R.tolist(), tb_abs=float(np.abs(R[iu]).mean()), so_cap=len(iu[0]),
               tren_03=int((np.abs(R[iu]) >= 0.3).sum()), lon_nhat=float(R[iu].max()))
b_stat, b_df, b_p, _ = bartlett_sphericity(R, n)
K, msa = kmo(R)
KQ['phu_hop'] = dict(bartlett=b_stat, df=b_df, p=b_p, chi2_05=stats.chi2.ppf(.95, b_df), kmo=K,
                     msa=msa.tolist(), msa_min=msa.min(), msa_min_bien=TEN[S[int(msa.argmin())]])

# =============================================================== 3. Trị riêng, số nhân tố
lam, E = eig_desc(R)
E = E * np.where(E.sum(0) < 0, -1.0, 1.0)
cum = np.cumsum(lam) / p * 100
pa, pa_tb = parallel_analysis(n, p, reps=1000)
KQ['tri_rieng'] = dict(lam=lam.tolist(), ti_le=(lam / p * 100).tolist(), cum=cum.tolist(), pa=pa.tolist(),
                       nhieu_cum6=float(pa_tb[:M].sum() / p * 100), kaiser=int((lam > 1).sum()),
                       m_pa=int((lam > pa).cumprod().sum()))
kiem('Kaiser và phân tích song song cùng cho m = 6', KQ['tri_rieng']['kaiser'] == M == KQ['tri_rieng']['m_pa'])
kiem('tổng trị riêng = p', abs(lam.sum() - p) < 1e-9)

# =============================================================== 4. Nghiệm PC chưa xoay
L, psi, _ = pc_factor(R, M)
kiem('L = E * căn(lambda)', np.allclose(L, E[:, :M] * np.sqrt(lam[:M])))
h2 = (L ** 2).sum(1)
Res = residual(R, L, psi)
ml = ml_factor(R, M)
ResML = residual(R, ml['L'], ml['psi'])


def dem(D):
    a = np.abs(D[iu])
    return dict(rmsr=rmsr(D), duoi_005=int((a < .05).sum()), giua=int(((a >= .05) & (a < .10)).sum()),
                tren_010=int((a >= .10).sum()), lon_nhat=float(a.max()))


KQ['L'] = dict(L=L.tolist(), E=E[:, :M].tolist(), h2=h2.tolist(), psi=psi.tolist(),
               tai_cheo=int(((np.abs(L) >= CUT).sum(1) >= 2).sum()))
KQ['phan_du'] = dict(pc=dem(Res), ml=dem(ResML), ml_heywood=ml['heywood'], ml_hoi_tu=ml['converged'],
                     ml_ti_le=float((ml['L'] ** 2).sum() / p * 100), Res=Res.tolist())


# =============================================================== 5. Varimax theo từng cặp trục


V0 = varimax_criterion(L)
Lr, Tr, vong = xoay_tung_cap(L)
Ls, T, idx, sgn = order_and_sign(Lr, Tr)
Lsvd = order_and_sign(varimax(L)[0])[0]
kiem('xoay từng cặp trùng varimax bằng SVD', np.abs(Ls - Lsvd).max() < 1e-4)
kiem("T'T = I", np.allclose(T.T @ T, np.eye(M)))
kiem('L* = L T', np.allclose(Ls, L @ T))
kiem("L*L*' = LL'", np.allclose(Ls @ Ls.T, L @ L.T))
kiem('h2 không đổi khi xoay', np.allclose((Ls ** 2).sum(1), h2))
ss0, ss = (L ** 2).sum(0), (Ls ** 2).sum(0)
nhan = [None] * M
for v, k in MOC.items():
    j = int(np.abs(Ls[S.index(v)]).argmax())
    kiem(f'nhân tố {k} có một cột riêng', nhan[j] is None)
    nhan[j] = k
nhom = np.abs(Ls).argmax(1)
KQ['xoay'] = dict(V0=V0, V_vong=[g[-1]['V'] for g in vong],
                  goc_max_vong=[max(abs(x['goc']) for x in g) for g in vong], vong1=vong[0], so_vong=len(vong),
                  T=T.tolist(), Ls=Ls.tolist(), ss0=ss0.tolist(), ss=ss.tolist(), tong=float(ss.sum()),
                  pt=(ss / p * 100).tolist(), pt0=(ss0 / p * 100).tolist(), nhan=nhan, nhom=nhom.tolist(),
                  tai_cheo=[(TEN[S[i]], np.sort(np.abs(Ls[i]))[::-1][:2].tolist()) for i in range(p)
                            if (np.abs(Ls[i]) >= CUT).sum() >= 2],
                  nho_nhat=float(np.abs(Ls).max(1).min()))

# =============================================================== 6. Liên hệ giữa sáu nhân tố
TB = np.empty((M, M))
for a in range(M):
    for b in range(M):
        i, j = np.where(nhom == a)[0], np.where(nhom == b)[0]
        o = [abs(R[s, t]) for s in i for t in j if s != t]
        TB[a, b] = np.mean(o)
Lp, Phi = promax(L)
Lvar = varimax(L)[0]
c = [int(np.argmax([abs(np.corrcoef(Lvar[:, q], Ls[:, j])[0, 1]) for q in range(M)])) for j in range(M)]
s_ = np.array([np.sign(Lvar[:, c[j]] @ Ls[:, j]) for j in range(M)])
kiem('ghép cột promax là một hoán vị', len(set(c)) == M)
Phi = Phi[np.ix_(c, c)] * np.outer(s_, s_)
Lp = Lp[:, c] * s_
kiem('promax cho cùng cách chia nhóm', bool((np.abs(Lp).argmax(1) == nhom).all()))
ngoai = ~np.eye(M, dtype=bool)
KQ['lien_he'] = dict(TB=TB.tolist(), Phi=Phi.tolist(), phi_max=float(np.abs(Phi[ngoai]).max()),
                     trong_min=float(np.diag(TB).min()), trong_max=float(np.diag(TB).max()),
                     ngoai_max=float(TB[ngoai].max()), ngoai_min=float(TB[ngoai].min()))

# =============================================================== 7. Điểm nhân tố
W = Ls @ np.linalg.inv(Ls.T @ Ls)
F = scores_ols(np.asarray(Z), Ls)
kiem('F = Z W', np.allclose(F, np.asarray(Z) @ W))
kiem('điểm sáu nhân tố không tương quan, phương sai 1', np.allclose(np.cov(F, rowvar=False), np.eye(M)))
KQ['diem'] = dict(W=W.tolist(), nam_nguoi=F[:5].tolist())


# =============================================================== 8. Độ vững
def nghiem(X_, S_, cach='pc'):
    R_ = corr(X_[S_])
    L_ = pc_factor(R_, M)[0] if cach == 'pc' else ml_factor(R_, M)['L']
    return varimax(L_)[0], eig_desc(R_)[0][:M].sum() / len(S_) * 100


vung = {}


def them(ten, L_, tl, **kw):
    vung[ten] = dict(phi=match_factors(Ls, L_)[1].tolist(), tl=tl, **kw)


them('ml', varimax(ml['L'])[0], KQ['phan_du']['ml_ti_le'])
L32, tl32 = nghiem(X32, COLS)
them('p32', L32[[COLS.index(v) for v in S]], tl32)
for ten, Y in (('nua_dau', X32.iloc[:n // 2]), ('nua_sau', X32.iloc[n // 2:])):
    L_, tl_ = nghiem(Y, S)
    S_lai = bo_dan(Y, lambda h, tl: h >= H2_MIN)[0]
    them(ten, L_, tl_, n=len(Y), chon_lai=len(S_lai), chung=len(set(S_lai) & set(S)),
         khac=sorted(TEN[v] for v in set(S_lai) ^ set(S)))
d2 = mahalanobis_sq(X)
nguong = stats.chi2.ppf(.999, p)
Y = X32[d2 <= nguong]
L_, tl_ = nghiem(Y, S)
them('bo_ngoai_lai', L_, tl_, n=len(Y), so_bo=int((d2 > nguong).sum()), nguong=nguong)
# thêm lại những phiếu chỉ trống ở các biến đã bỏ, tức có đủ 18 biến được giữ
Y = df[S].dropna()
Y = Y[Y.std(axis=1, ddof=0) > 0]
L_, tl_ = nghiem(Y, S)
them('du_18_bien', L_, tl_, n=len(Y), so_them=len(Y) - n)
# thang thứ bậc: thay tương quan Pearson bằng tương quan đa chuỗi (polychoric)
Rdc = tuong_quan_da_chuoi(X)
them('da_chuoi', varimax(pc_factor(Rdc, M)[0])[0], eig_desc(Rdc)[0][:M].sum() / p * 100)
rng = np.random.default_rng(2026)
P, TL = [], []
for _ in range(500):
    L_, tl_ = nghiem(X32.iloc[rng.choice(n, n // 2, replace=False)], S)
    P.append(match_factors(Ls, L_)[1])
    TL.append(tl_)
vung['ngau_nhien'] = dict(phi=np.percentile(P, 5, axis=0).tolist(), tl=float(np.median(TL)),
                          tl_min=float(min(TL)), tl_max=float(max(TL)))
KQ['vung'] = vung

# =============================================================== 9. Đối chiếu theo mục 9.6 của Johnson - Wichern
def kiem_dinh_m(R_, n_, ds):
    """(9-39): với từng m trong ds, kiểm định H0 "m nhân tố là đủ" trên nghiệm ML."""
    o_ = []
    for m in ds:
        f_ = ml_factor(R_, m)
        t_ = ml_lr_test(R_, f_['L'], f_['psi'], n_)
        o_.append(dict(m=m, stat=t_['stat'], df=t_['df'], nguong=stats.chi2.ppf(.95, t_['df']), p=t_['p'], rmsea=t_['rmsea'],
                       rmsr=rmsr(residual(R_, f_['L'], f_['psi'])), heywood=f_['heywood'],
                       tl_pc=eig_desc(R_)[0][:m].sum() / len(R_) * 100))
    return o_


sach = dict(kiem_dinh=kiem_dinh_m(R, n, (5, 6, 7, 8)))
sach['chan_9_19'] = dict(ss_phan_du=float((Res ** 2).sum()), chan=float((lam[M:] ** 2).sum()))
kiem('(9-19): tổng bình phương phần dư không vượt chặn', sach['chan_9_19']['ss_phan_du'] <= sach['chan_9_19']['chan'])
# phần dư của các cặp cùng nhân tố và khác nhân tố
cung = nhom[iu[0]] == nhom[iu[1]]
d_ = Res[iu]
sach['phan_du_nhom'] = dict(cung=int(cung.sum()), cung_am=int((d_[cung] < 0).sum()),
                            lon_cung=int((np.abs(d_[cung]) >= .1).sum()),
                            rms_cung=float(np.sqrt((d_[cung] ** 2).mean())),
                            rms_khac=float(np.sqrt((d_[~cung] ** 2).mean())))
# sáu nhân tố của 18 biến giải thích bao nhiêu phần trăm phương sai của đủ 32 biến
sach['tl_tren_32'] = float(ss.sum() / 32 * 100)
sach['kmo_32'] = float(kmo(corr(X32))[0])
# nghiệm ML: chia nhóm, h2, cặp Internet - Máy tính
Lml = match_factors(Ls, varimax(ml['L'])[0])[0]
kiem('ML cho cùng cách chia nhóm', bool((np.abs(Lml).argmax(1) == nhom).all()))
i5, i6 = S.index('Internet'), S.index('PC')
h_ml = (Lml ** 2).sum(1)
sach['ml'] = dict(h2_duoi_05=int((h_ml < .5).sum()), tai_internet=float(np.abs(Lml[i5]).max()),
                  h2_internet=float(h_ml[i5]), du_internet_may_tinh=float(ResML[i5, i6]))
Lpm, Phim = promax(ml['L'])
nm = np.abs(Lpm).argmax(1)
kiem('promax trên ML cho cùng cách chia nhóm', all((nm[a] == nm[b]) == (nhom[a] == nhom[b]) for a in range(p) for b in range(p)))
sach['ml']['phi_max'] = float(np.abs(Phim[ngoai]).max())
a_, b_ = np.unravel_index(np.abs(Phim * ngoai).argmax(), Phim.shape)
sach['ml']['phi_max_cap'] = sorted(nhan[nhom[np.where(nm == k_)[0][0]]] for k_ in (a_, b_))
# so trực tiếp hai nửa mẫu, và thử thêm nhân tố thứ bảy
def xoay_m(Y_, m): return varimax(pc_factor(corr(Y_[S]), m)[0])[0]


sach['nua_nua'] = {str(m): match_factors(xoay_m(X32.iloc[:n // 2], m), xoay_m(X32.iloc[n // 2:], m))[1].tolist()
                   for m in (6, 7)}
L7 = order_and_sign(xoay_m(X32, 7))[0]
g7 = np.abs(L7).argmax(1)
sach['m7'] = dict(nhom=[[(TEN[S[i]], float(L7[i, j])) for i in np.where(g7 == j)[0]] for j in range(7)],
                  phi=match_factors(Ls, L7)[1].tolist())


# quy tắc bỏ biến có phụ thuộc m và ngưỡng đặt trước không; và nó làm gì với số ngẫu nhiên
def bo_dan_so(V, m, h2_min):
    cot = list(range(V.shape[1]))
    while True:
        h_ = 1 - pc_factor(np.corrcoef(V[:, cot], rowvar=False), m)[1]
        if h_.min() >= h2_min:
            return cot
        cot.pop(int(h_.argmin()))


V32 = X32.values.astype(float)
sach['doi_m'] = []
for m in range(4, 10):
    cot = bo_dan_so(V32, m, H2_MIN)
    lm_ = eig_desc(np.corrcoef(V32[:, cot], rowvar=False))[0]
    sach['doi_m'].append(dict(m=m, p=len(cot), kaiser=int((lm_ > 1).sum()),
                              song_song=int((lm_ > parallel_analysis(n, len(cot), reps=1000)[0]).cumprod().sum())))
sach['doi_nguong'] = []
for h_min in (.35, .40, .45, .50, .55):
    ten_ = [COLS[k_] for k_ in bo_dan_so(V32, M, h_min)]
    ch_ = [v for v in S if v in ten_]
    La = varimax(pc_factor(corr(X32[ten_]), M)[0])[0][[ten_.index(v) for v in ch_]]
    sach['doi_nguong'].append(dict(h2_min=h_min, p=len(ten_), phi_min=float(match_factors(Ls[[S.index(v) for v in ch_]], La)[1].min())))
rng = np.random.default_rng(2026)
o_ = []
for _ in range(100):
    Vn = rng.standard_normal((n, 32))
    cot = bo_dan_so(Vn, M, H2_MIN)
    o_.append((len(cot), eig_desc(np.corrcoef(Vn[:, cot], rowvar=False))[0][:M].sum() / len(cot) * 100))
sach['bo_bien_nhieu'] = dict(p=float(np.mean([a[0] for a in o_])), tl=float(np.mean([a[1] for a in o_])))
# phép xoay đầu tiên, cặp (F1, F2): cos, sin và hàng Sinh học trước, sau khi xoay
g1 = np.radians(vong[0][0]['goc'])
x_, y_ = L[S.index('Biology'), :2]
sach['xoay_12'] = dict(cos=float(np.cos(g1)), sin=float(np.sin(g1)), truoc=[float(x_), float(y_)],
                       sau=[float(x_ * np.cos(g1) + y_ * np.sin(g1)), float(-x_ * np.sin(g1) + y_ * np.cos(g1))])
# các hệ số tải phụ lớn nhất sau xoay
phu = [(TEN[S[i]], j + 1, float(Ls[i, j])) for i in range(p) for j in range(M) if j != nhom[i]]
sach['tai_phu'] = sorted(phu, key=lambda a: -abs(a[2]))[:6]
KQ['sach'] = sach

# =============================================================== 9b. Độ ổn định và điều kiện áp dụng
bs = {}
# giả thiết chuẩn: độ lệch từng biến và kiểm định độ lệch nhiều chiều của Mardia, n*b1/6 ~ chi2(p(p+1)(p+2)/6)
Vx = X.values.astype(float)
Vc = Vx - Vx.mean(0)
Gm = Vc @ np.linalg.inv(Vc.T @ Vc / n) @ Vc.T
df_ = p * (p + 1) * (p + 2) // 6
bs['mardia'] = dict(stat=float((Gm ** 3).sum() / n / 6), df=df_, nguong=float(stats.chi2.ppf(.95, df_)),
                    do_lech={TEN[v]: float(a) for v, a in zip(S, stats.skew(Vx))})


def phi_nho_nhat(L1_, L2_):
    return np.asarray(match_factors(L1_, L2_)[1])


# chia đôi ngẫu nhiên rồi so TRỰC TIẾP hai nửa, nghiệm PC, m = 6 và 7
rng = np.random.default_rng(2026)
chia = [rng.permutation(n) for _ in range(500)]
bs['chia_doi'] = {}
for m in (6, 7):
    q_ = np.array([phi_nho_nhat(xoay_m(X32.iloc[a[:n // 2]], m), xoay_m(X32.iloc[a[n // 2:]], m)) for a in chia])
    nho = q_.min(1)
    bs['chia_doi'][str(m)] = dict(trung_vi=float(np.median(nho)), pv5=float(np.percentile(nho, 5)),
                                  duoi_095=float((nho < .95).mean() * 100))


# nghiệm ML, m = 6: chia theo thứ tự và 100 lần chia ngẫu nhiên
def xoay_ml(Y_): return varimax(ml_factor(corr(Y_[S]), M)['L'])[0]


q_ = [phi_nho_nhat(xoay_ml(X32.iloc[a[:n // 2]]), xoay_ml(X32.iloc[a[n // 2:]])).min() for a in chia[:100]]
bs['chia_doi_ml'] = dict(thu_tu=float(phi_nho_nhat(xoay_ml(X32.iloc[:n // 2]), xoay_ml(X32.iloc[n // 2:])).min()),
                         trung_vi=float(np.median(q_)))
# chọn biến trên nửa này, tính tỷ lệ phương sai trên nửa kia
bs['chon_cheo'] = []
for a, b in ((X32.iloc[:n // 2], X32.iloc[n // 2:]), (X32.iloc[n // 2:], X32.iloc[:n // 2])):
    S_ = bo_dan(a, lambda h, tl: h >= H2_MIN)[0]
    bs['chon_cheo'].append(dict(p=len(S_), nua_chon=float(nghiem(a, S_)[1]), nua_kia=float(nghiem(b, S_)[1])))
# thang thứ bậc: thay tương quan Pearson bằng Spearman
bs['spearman'] = phi_nho_nhat(Ls, varimax(pc_factor(corr(X.rank()), M)[0])[0]).tolist()
KQ['bo_sung'] = bs

(ROOT / 'results' / 'ket_qua_18_bien.json').write_text(
    json.dumps(KQ, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding='utf-8')
nh = [TEN[v] for v in S]
fc = [f'F{j + 1}' for j in range(M)]
for ten, A, cot in (('R', R, nh), ('E', E[:, :M], fc), ('L_chua_xoay', L, fc), ('phan_du', Res, nh),
                    ('L_sau_xoay', Ls, fc), ('W_he_so_diem', W, fc)):
    pd.DataFrame(A, index=nh, columns=cot).to_csv(CSV / f'{ten}.csv', encoding='utf-8-sig', float_format='%.6f')
pd.DataFrame(T, index=fc, columns=[c_ + '*' for c_ in fc]).to_csv(CSV / 'T.csv', encoding='utf-8-sig', float_format='%.6f')
pd.DataFrame(Phi, index=fc, columns=fc).to_csv(CSV / 'Phi_promax.csv', encoding='utf-8-sig', float_format='%.6f')

# =============================================================== 10. Bảng LaTeX
BANG = {}


def so(x, d=2):
    s = f'{x:.{d}f}'
    if float(s) == 0:
        s = s.lstrip('-')
    return s.replace('-', '$-$')


def dam(x, d=2):
    return r'\so{' + so(x, d) + '}'


def bang(ten, dau, dong, cot):
    BANG[ten] = '\n'.join([rf'\begin{{tabular}}{{{cot}}}', r'\hline', r'\tren ' + dau + r'\duoi\\', r'\hline'] +
                          dong + [r'\hline', r'\end{tabular}'])


def cuoi(dong):
    dong[0] = r'\tren ' + dong[0]
    dong[-1] = dong[-1][:-2] + r'\duoi\\'
    return dong


xi = [f'$X_{{{i + 1}}}$' for i in range(p)]
F0 = ' & '.join(f'$F_{j + 1}$' for j in range(M))
F1 = ' & '.join(f'$F^*_{j + 1}$' for j in range(M))
F2 = ' & '.join(rf'$F^*_{j + 1}$ {TEN_NT[nhan[j]]}' for j in range(M))

# các bước bỏ biến: ba khối cạnh nhau
k = -(-len(buoc) // 3)
o = [f'{b["p"]} & {b["tl"]:.1f} & {TEN[b["bien"]]} & {b["h2"]:.2f}' for b in buoc[:-1]]
o.append(rf'\textbf{{{p}}} & \textbf{{{buoc[-1]["tl"]:.1f}}} & \textbf{{dừng}} & \textbf{{{buoc[-1]["h2"]:.2f}}}')
o += [' & & & '] * (3 * k - len(o))
dau = r'$p$ & \% & biến bị bỏ & $h^2$'
bang('chon', ' & & '.join([dau] * 3), cuoi([' & & '.join(o[i + k * t] for t in range(3)) + r'\\' for i in range(k)]),
     '@{}' + 'c@{\\quad}'.join(['rrlr'] * 3) + '@{}')
BANG['danhsach'] = ', '.join(rf'\mbox{{$X_{{{i + 1}}}$ {TEN[v]}}}' for i, v in enumerate(S)) + '.'
# X và Z
d1 = [f'Người {i + 1} & ' + ' & '.join(f'{int(x)}' for x in X.iloc[i]) + r'\\' for i in range(4)]
d1 += [r'\hline', r'\tren $\bar x_j$ & ' + ' & '.join(so(x) for x in tb) + r'\\', '$s_j$ & ' + ' & '.join(so(x) for x in sd) + r'\duoi\\']
d1[0] = r'\tren ' + d1[0]
bang('X', r'$\mathbf X$ & ' + ' & '.join(xi), d1, '@{}l' + 'r' * p + '@{}')
bang('Z', r'$\mathbf Z$ & ' + ' & '.join(xi),
     cuoi([f'Người {i + 1} & ' + ' & '.join(so(x) for x in np.asarray(Z)[i]) + r'\\' for i in range(4)]), '@{}l' + 'r' * p + '@{}')


def tam_giac(A, to, ten, cheo):
    dong = []
    for i in range(p):
        o = [dam(A[i, j]) if to(A[i, j]) else so(A[i, j]) for j in range(i)] + [cheo] + [''] * (p - 1 - i)
        dong.append(f'{xi[i]} {TEN[S[i]]} & ' + ' & '.join(o) + r'\\')
    bang(ten, ' & ' + ' & '.join(xi), cuoi(dong), '@{}l' + 'r' * p + '@{}')


tam_giac(R, lambda r: abs(r) >= .3, 'R', '1')
tam_giac(Res, lambda r: abs(r) >= .1, 'phandu', '0')
# trị riêng
d1 = [r'$\hat\lambda_j$ & ' + ' & '.join(dam(x) if j < M else so(x) for j, x in enumerate(lam)) + r'\\',
      r'ngưỡng nhiễu & ' + ' & '.join(so(x) for x in pa) + r'\\',
      r'\% phương sai & ' + ' & '.join(so(x, 1) for x in lam / p * 100) + r'\\',
      r'\% tích luỹ & ' + ' & '.join(dam(x, 1) if j == M - 1 else so(x, 1) for j, x in enumerate(cum)) + r'\\']
bang('tririeng', '$j$ & ' + ' & '.join(str(j + 1) for j in range(p)), cuoi(d1), '@{}l' + 'r' * p + '@{}')
# so sánh các phương án p, m
b15 = buoc70[-1]
h1 = [int((nhom == j).sum()) for j in range(M)]
R15 = corr(X32[S70])
n15 = np.abs(varimax(pc_factor(R15, M)[0])[0]).argmax(1)
it15, it18 = int((np.bincount(n15, minlength=M) < 3).sum()), int((np.array(h1) < 3).sum())
def dem_nhom(Xs, m):
    """Sau varimax, đếm số nhân tố có dưới 3 biến và số nhân tố chỉ có 1 biến (xếp theo |tải| lớn nhất)."""
    c_ = np.bincount(np.abs(varimax(pc_factor(corr(Xs), m)[0])[0]).argmax(1), minlength=m)
    return dict(duoi3=int((c_ < 3).sum()), duoi2=int((c_ < 2).sum()))


KQ['dem_nhom'] = {'32_6': dem_nhom(X32, 6), '32_14': dem_nhom(X32, 14), '18_6': dem_nhom(X, 6),
                  '18_7': dem_nhom(X, 7), '15_6': dem_nhom(X32[S70], 6)}
i7 = S.index('Biology')
KQ['vi_du'] = dict(can_lam1=float(np.sqrt(lam[0])), e71=float(E[i7, 0]), l71=float(L[i7, 0]), l7=L[i7].tolist(),
                   t1=T[:, 0].tolist(), tich=(L[i7] * T[:, 0]).tolist(), lsao71=float(Ls[i7, 0]),
                   lsao7=Ls[i7].tolist(), h7=float(h2[i7]), bon_phi=float(4 * vong[0][0]['goc']))
KQ['so_sanh'] = dict(p15=b15, it15=it15, it18=it18, lam14_32=float(lam32[KQ['chon_bien']['m70_32'] - 1]))
# E và L
d1 = [f'{xi[i]} {TEN[S[i]]} & ' + ' & '.join(so(x) for x in E[i, :M]) + ' & & ' +
      ' & '.join(dam(x) if abs(x) >= CUT else so(x) for x in L[i]) + f' & {so(h2[i])} & {so(psi[i])}' + r'\\' for i in range(p)]
d1 += [r'\hline', r'\tren $\hat\lambda_j$ & ' + ' & '.join(so(x) for x in lam[:M]) + ' & & ' + ' & '.join(so(x) for x in ss0) +
       f' & {so(ss0.sum())} & {so(psi.sum())}' + r'\duoi\\']
d1[0] = r'\tren ' + d1[0]
bang('EL', ' & ' + ' & '.join(rf'$\hat{{\mathbf e}}_{j + 1}$' for j in range(M)) + ' & & ' + F0 + r' & $h_i^2$ & $\psi_i$', d1,
     '@{}l' + 'r' * M + 'c' + 'r' * M + 'rr@{}')
# 15 góc của vòng 1
o = [f'({a["cap"][0]},{a["cap"][1]}) & {so(a["goc"], 1)}$^\\circ$ & {a["V"]:.3f}' for a in vong[0]]
bang('goc', ' & & '.join([r'cặp & $\varphi$ & $V$'] * 3), cuoi([' & & '.join(o[i + 5 * t] for t in range(3)) + r'\\' for i in range(5)]),
     '@{}' + 'c@{\\ \\ }'.join(['lrr'] * 3) + '@{}')
hv = [v for v in range(len(vong)) if v < 5]
bang('vong', 'Sau vòng & 0 & ' + ' & '.join(str(v + 1) for v in hv),
     cuoi(['$V$ & ' + f'{V0:.4f} & ' + ' & '.join(f'{KQ["xoay"]["V_vong"][v]:.4f}' for v in hv) + r'\\',
           r'góc lớn nhất & -- & ' + ' & '.join(so(KQ['xoay']['goc_max_vong'][v], 2) + r'$^\circ$' for v in hv) + r'\\']),
     '@{}l' + 'r' * (len(hv) + 1) + '@{}')
# T
bang('T', r'$\mathbf T$ & ' + F1, cuoi([f'$F_{i + 1}$ & ' + ' & '.join(so(x, 3) for x in T[i]) + r'\\' for i in range(M)]), '@{}l' + 'r' * M + '@{}')
# L*
d1, thu_tu = [], sorted(range(p), key=lambda i: (nhom[i], -abs(Ls[i, nhom[i]])))
for i in thu_tu:
    d1.append(f'{xi[i]} {TEN[S[i]]} & ' + ' & '.join(dam(x) if abs(x) >= CUT else so(x) for x in Ls[i]) + f' & {so(h2[i])} & {so(psi[i])}' + r'\\')
d1 += [r'\hline', r'\tren Tổng bình phương & ' + ' & '.join(so(x) for x in ss) + f' & {so(ss.sum())} & {so(psi.sum())}' + r'\\',
       r'\% phương sai & ' + ' & '.join(so(x, 1) for x in ss / p * 100) + f' & {so(ss.sum() / p * 100, 1)} & {so(psi.sum() / p * 100, 1)}' + r'\duoi\\']
d1[0] = r'\tren ' + d1[0]
bang('Lsao', ' & ' + F1 + r' & $h_i^2$ & $\psi_i$', d1, '@{}l' + 'r' * M + 'rr@{}')
# 6 x 6
bang('TB', ' & ' + F1, cuoi([f'$F^*_{i + 1}$ {TEN_NT[nhan[i]]} & ' + ' & '.join(dam(TB[i, j]) if i == j else so(TB[i, j]) for j in range(M)) + r'\\'
                             for i in range(M)]), '@{}l' + 'r' * M + '@{}')
bang('Phi', ' & ' + F1, cuoi([f'$F^*_{i + 1}$ & ' + ' & '.join('1' if i == j else (dam(Phi[i, j]) if abs(Phi[i, j]) >= .2 else so(Phi[i, j])) for j in range(M)) + r'\\'
                              for i in range(M)]), '@{}l' + 'r' * M + '@{}')
# W, điểm
bang('W', ' & ' + F1, cuoi([f'{xi[i]} {TEN[S[i]]} & ' + ' & '.join(dam(x) if j == nhom[i] else so(x) for j, x in enumerate(W[i])) + r'\\' for i in thu_tu]),
     '@{}l' + 'r' * M + '@{}')
bang('diem', ' & ' + F1, cuoi([f'Người {i + 1} & ' + ' & '.join(so(x) for x in F[i]) + r'\\' for i in range(4)]), '@{}l' + 'r' * M + '@{}')
# kiểm định số nhân tố (9-39)
bang('kiemdinh', r'$m$ & \% (PC) & RMSR & RMSEA & $\chi^2$ & $\nu$ & $\chi^2_\nu(0.05)$ & Kiểm định',
     cuoi([f'{a["m"]} & {a["tl_pc"]:.1f} & {a["rmsr"]:.3f} & {a["rmsea"]:.3f} & {a["stat"]:.1f} & {a["df"]:.0f} & {a["nguong"]:.1f} & ' +
           ('bác bỏ' if a['stat'] > a['nguong'] else 'không bác bỏ') + (' (Heywood)' if a['heywood'] else '') + r'\\'
           for a in KQ['sach']['kiem_dinh']]), '@{}rrrrrrrl@{}')
# độ vững
v_ = vung
dg = [(rf'Nửa đầu mẫu ($n={v_["nua_dau"]["n"]}$)', 'nua_dau'), (rf'Nửa sau mẫu ($n={v_["nua_sau"]["n"]}$)', 'nua_sau'),
      (r'500 nửa mẫu ngẫu nhiên (phân vị 5\%)', 'ngau_nhien'),
      (rf'Bỏ {v_["bo_ngoai_lai"]["so_bo"]} ngoại lai ($n={v_["bo_ngoai_lai"]["n"]}$)', 'bo_ngoai_lai'),
      (rf'Thêm {v_["du_18_bien"]["so_them"]} phiếu đủ 18 biến ($n={v_["du_18_bien"]["n"]}$)', 'du_18_bien'),
      ('Tương quan đa chuỗi thay Pearson', 'da_chuoi'),
      ('Giữ đủ 32 biến', 'p32'), ('Hợp lý cực đại (ML) thay PC', 'ml')]
bang('vung', r'Thay đổi so với nghiệm chính & ' + F1 + r' & \% giải thích',
     cuoi([f'{a} & ' + ' & '.join(so(x, 3) for x in v_[b]['phi']) + f' & {v_[b]["tl"]:.1f}' + r'\\' for a, b in dg]), '@{}l' + 'r' * M + 'r@{}')
(ROOT / 'results' / 'ket_qua_18_bien.json').write_text(
    json.dumps(KQ, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding='utf-8')
for ten, s in BANG.items():
    (TAB / f's18_{ten}.tex').write_text(s + '\n', encoding='utf-8')
