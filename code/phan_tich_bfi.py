# -*- coding: utf-8 -*-
"""
phan_tich_bfi.py - Bộ dữ liệu thứ hai của báo cáo: 25 câu hỏi tính cách (bfi, gói psychTools của R).

Khác với bộ sở thích, thang này được THIẾT KẾ sẵn cho năm nhân tố (A, C, E, N, O; mỗi nhân tố 5 câu),
nên dùng để kiểm tra: quy trình có tự tìm lại được cấu trúc đã biết hay không.
Vì vậy giữ đủ 25 câu, không bỏ biến; tên và số nhân tố thiết kế KHÔNG được đưa vào phép tính;
danh sách câu ngược chiều chỉ dùng để chọn chiều dương cho từng cột sau khi đã xoay xong.

Chạy:  python code/phan_tich_bfi.py      Ghi: results/ket_qua_bfi.json, results/ma_tran_bfi/*.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fa_core import (corr, eig_desc, bartlett_sphericity, kmo, parallel_analysis, pc_factor, ml_factor,
                     residual, rmsr, varimax, varimax_criterion, xoay_tung_cap, promax, order_and_sign,
                     match_factors, ml_lr_test, tuong_quan_da_chuoi)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / 'results' / 'ma_tran_bfi'
CSV.mkdir(parents=True, exist_ok=True)

CAU = [f'{k}{i}' for k in 'ACENO' for i in range(1, 6)]
NGUOC = {'A1', 'C4', 'C5', 'E1', 'E2', 'O2', 'O5'}      # câu hỏi ngược chiều, theo bfi.keys của psychTools
KQ = {}


def kiem(ten, dung):
    if not dung:
        raise SystemExit(f'DỪNG: sai ở phép kiểm "{ten}"')
    print('đạt:', ten)


df = pd.read_csv(ROOT / 'data' / 'bfi.csv')
X0 = df[CAU]
X = X0.dropna()
mot_muc = int((X.std(axis=1, ddof=0) == 0).sum())
X = X[X.std(axis=1, ddof=0) > 0].astype(float)
n, p = X.shape
kiem('mọi câu trả lời nằm trong 1..6', bool(X.isin(range(1, 7)).all().all()))
KQ['mau'] = dict(goc=len(df), thieu=int(X0.isna().any(axis=1).sum()), mot_muc=mot_muc, n=n, p=p, n_p=n / p,
                 o_trong=int(X0.isna().sum().sum()), ti_le_trong=float(X0.isna().mean().mean() * 100),
                 tb=X.mean().tolist(), sd=X.std(ddof=1).tolist())

R = corr(X)
iu = np.triu_indices(p, 1)
cung = np.array([CAU[i][0] == CAU[j][0] for i, j in zip(*iu)])
a = np.abs(R[iu])
st, bdf, pv, _ = bartlett_sphericity(R, n)
KQ['R'] = dict(R=R.tolist(), tb_abs=a.mean(), tren_03=int((a >= .3).sum()), so_cap=len(a),
               tren_03_cung=int(((a >= .3) & cung).sum()), bartlett=st, df=bdf, chi2_05=stats.chi2.ppf(.95, bdf),
               kmo=kmo(R)[0])

lam, E = eig_desc(R)
pa, pa_tb = parallel_analysis(n, p, reps=1000)
cum = np.cumsum(lam) / p * 100
KQ['tri_rieng'] = dict(lam=lam.tolist(), pa=pa.tolist(), ti_le=(lam / p * 100).tolist(), cum=cum.tolist(),
                       kaiser=int((lam > 1).sum()), m_pa=int((lam > pa).cumprod().sum()),
                       m70=int((cum < 70).sum() + 1), nhieu_cum5=float(pa_tb[:5].sum() / p * 100))
M = KQ['tri_rieng']['m_pa']
kiem('phân tích song song cho m = 5', M == 5)

L, psi, _ = pc_factor(R, M)
h2 = 1 - psi
D = residual(R, L, psi)
d = np.abs(D[iu])
KQ['phan_du'] = dict(rmsr=rmsr(D), duoi_005=int((d < .05).sum()), giua=int(((d >= .05) & (d < .1)).sum()),
                     tren_010=int((d >= .1).sum()), lon_nhat=float(d.max()))

V0 = varimax_criterion(L)
Lr, Tr, vong = xoay_tung_cap(L)
Ls, T, _, _ = order_and_sign(Lr, Tr)
# chiều của nhân tố: để các câu hỏi thuận có hệ số tải dương (đổi dấu cả cột của L* lẫn T)
for j in range(M):
    i = int(np.abs(Ls[:, j]).argmax())
    if (Ls[i, j] > 0) == (CAU[i] in NGUOC):
        Ls[:, j] *= -1
        T[:, j] *= -1
kiem('trùng varimax bằng SVD', np.abs(np.abs(Ls) - np.abs(order_and_sign(varimax(L)[0])[0])).max() < 1e-4)
kiem("L* = L T, T'T = I", np.allclose(Ls, L @ T) and np.allclose(T.T @ T, np.eye(M)))
kiem('h2 không đổi', np.allclose((Ls ** 2).sum(1), h2))
nhom = np.abs(Ls).argmax(1)
chu = [''.join(sorted({CAU[i][0] for i in np.where(nhom == j)[0]})) for j in range(M)]
KQ['xoay'] = dict(V0=V0, V_vong=[g[-1]['V'] for g in vong], vong1=vong[0], so_vong=len(vong),
                  goc_max_vong=[max(abs(x['goc']) for x in g) for g in vong], T=T.tolist(), L=L.tolist(),
                  Ls=Ls.tolist(), h2=h2.tolist(), psi=psi.tolist(), ss0=(L ** 2).sum(0).tolist(),
                  ss=(Ls ** 2).sum(0).tolist(), tong=float((Ls ** 2).sum()), pt=((Ls ** 2).sum(0) / p * 100).tolist(), chu=chu, nhom=nhom.tolist(),
                  dung_nhom=int(sum(chu[nhom[i]] == CAU[i][0] for i in range(p))),
                  dung_dau=int(sum((Ls[i, nhom[i]] < 0) == (CAU[i] in NGUOC) for i in range(p))),
                  tai_min=float(np.abs(Ls).max(1).min()), tai_min_cau=CAU[int(np.abs(Ls).max(1).argmin())],
                  h2_min=float(h2.min()), h2_min_cau=CAU[int(h2.argmin())],
                  h2_duoi_05=int((h2 < .5).sum()),
                  cheo=[(CAU[i], np.round(Ls[i], 2).tolist()) for i in range(p) if (np.abs(Ls[i]) >= .4).sum() > 1],
                  cheo_truoc=int(((np.abs(L) >= .4).sum(1) > 1).sum()))

Lvar = varimax(L)[0]
Lp, Phi = promax(L)
c = [int(np.abs(np.corrcoef(Lvar.T, Ls[:, j])[-1, :-1]).argmax()) for j in range(M)]
kiem('ghép cột promax là một hoán vị', len(set(c)) == M)
sg = np.array([np.sign(Lvar[:, c[j]] @ Ls[:, j]) for j in range(M)])
Phi = Phi[np.ix_(c, c)] * np.outer(sg, sg)
KQ['Phi'] = dict(Phi=Phi.tolist(), max=float(np.abs(Phi[~np.eye(M, dtype=bool)]).max()))

vung = {}
ml = ml_factor(R, M)
vung['ml'] = dict(phi=match_factors(Ls, varimax(ml['L'])[0])[1].tolist(), heywood=ml['heywood'],
                  tl=float((ml['L'] ** 2).sum() / p * 100))
for ten, Y in (('nua_dau', X.iloc[:n // 2]), ('nua_sau', X.iloc[n // 2:])):
    Rh = corr(Y)
    vung[ten] = dict(n=len(Y), phi=match_factors(Ls, varimax(pc_factor(Rh, M)[0])[0])[1].tolist(),
                     tl=float(eig_desc(Rh)[0][:M].sum() / p * 100))
# lấy m = 6 theo Kaiser thì nhân tố thứ sáu là gì
L6 = varimax(pc_factor(R, 6)[0])[0]
g6 = np.abs(L6).argmax(1)
vung['m6'] = dict(nhom=[[(CAU[i], round(float(L6[i, j]), 2)) for i in np.where(g6 == j)[0]] for j in range(6)])
KQ['vung'] = vung

# đối chiếu theo mục 9.6 của sách: kiểm định (9-39), chặn (9-19), so trực tiếp hai nửa mẫu, promax trên nghiệm ML
t_ = ml_lr_test(R, ml['L'], ml['psi'], n)
nua = [varimax(pc_factor(corr(Y), M)[0])[0] for Y in (X.iloc[:n // 2], X.iloc[n // 2:])]
KQ['sach'] = dict(kiem_dinh=dict(stat=t_['stat'], df=t_['df'], nguong=stats.chi2.ppf(.95, t_['df']), p=t_['p'],
                                 rmsea=t_['rmsea']),
                  ss_phan_du=float((D ** 2).sum()), chan=float((lam[M:] ** 2).sum()),
                  nua_nua=match_factors(nua[0], nua[1])[1].tolist(), rmsr_ml=rmsr(residual(R, ml['L'], ml['psi'])),
                  phi_max_ml=float(np.abs(promax(ml['L'])[1][~np.eye(M, dtype=bool)]).max()),
                  ml_dung_nhom=bool((np.abs(match_factors(Ls, varimax(ml['L'])[0])[0]).argmax(1) == nhom).all()))

# thang thứ bậc: thay tương quan Pearson bằng tương quan đa chuỗi (polychoric)
KQ['vung']['da_chuoi'] = match_factors(Ls, varimax(pc_factor(tuong_quan_da_chuoi(X), M)[0])[0])[1].tolist()

# chia đôi ngẫu nhiên rồi so trực tiếp hai nửa: ở cỡ mẫu đầy đủ, và ở cỡ mẫu của bộ sở thích (884 người, mỗi nửa 442)
# để so độ lặp lại của hai bộ mà không lẫn ảnh hưởng của cỡ mẫu
Vb = X.values
KQ['chia_doi'] = {}
for co_mau in (n, 884):
    rng = np.random.default_rng(2026)
    nho = []
    for _ in range(500):
        k = rng.permutation(n)[:co_mau]
        hai = [varimax(pc_factor(corr(Vb[i]), M)[0])[0] for i in (k[:co_mau // 2], k[co_mau // 2:])]
        nho.append(match_factors(*hai)[1].min())
    KQ['chia_doi'][str(co_mau)] = dict(trung_vi=float(np.median(nho)), duoi_095=float((np.array(nho) < .95).mean() * 100))
    print('chia đôi', co_mau, KQ['chia_doi'][str(co_mau)])

(ROOT / 'results' / 'ket_qua_bfi.json').write_text(
    json.dumps(KQ, ensure_ascii=False, indent=1, default=lambda o: o.item()), encoding='utf-8')
fc = [f'F{j + 1}' for j in range(M)]
for ten, A, ix, co in (('R', R, CAU, CAU), ('L_chua_xoay', L, CAU, fc), ('L_sau_xoay', Ls, CAU, fc),
                       ('T', T, fc, fc), ('Phi_promax', Phi, fc, fc), ('phan_du', D, CAU, CAU)):
    pd.DataFrame(A, index=ix, columns=co).to_csv(CSV / f'{ten}.csv', encoding='utf-8-sig', float_format='%.6f')
print('ghi xong results/ket_qua_bfi.json')
