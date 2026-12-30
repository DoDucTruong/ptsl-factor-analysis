# -*- coding: utf-8 -*-
"""
kiem_tra_cheo.py — Kiểm tra chéo phần cài đặt trong fa_core.py:
  (A) So với thư viện độc lập (scikit-learn FactorAnalysis, ước lượng ML bằng SVD).
  (B) Kiểm các ĐẲNG THỨC LÝ THUYẾT trong J&W Chương 9 bằng số.
Mỗi dòng in ra: [ĐẠT]/[LỖI] + nội dung.
Dữ liệu thử là đủ 32 biến sở thích; không phụ thuộc script nào khác ngoài fa_core.py và bien.py.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
try:
    from sklearn.decomposition import FactorAnalysis
except ImportError:                # máy không có scikit-learn: vẫn chạy phần (B), báo rõ phần (A) bị bỏ qua
    FactorAnalysis = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fa_core import (standardize, corr, eig_desc, bartlett_sphericity, kmo,
                     partial_corr_matrix, pc_factor, ml_factor, ml_lr_test, residual,
                     varimax, varimax_criterion, order_and_sign, scores_regression,
                     scores_bartlett, congruence, match_factors)
from bien import COLS

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'results').mkdir(exist_ok=True)
out = open(ROOT / 'results' / 'kiem_tra_cheo.txt', 'w', encoding='utf-8')
n_fail = 0


def check(ok, msg):
    global n_fail
    n_fail += (not ok)
    line = ('[ĐẠT] ' if ok else '[LỖI] ') + msg
    print(line)
    out.write(line + '\n')


df = pd.read_csv(ROOT / 'data' / 'responses.csv')
H = df[COLS].dropna()
H = H[H.std(axis=1, ddof=0) > 0]
X = H.values.astype(float)
n, p = X.shape
m = 6
Z = standardize(X)
R = corr(X)

# ---------------------------------------------------------------- (B) lý thuyết
check(np.allclose(np.cov(Z, rowvar=False), R), 'Hiệp phương sai mẫu của dữ liệu chuẩn hoá = R')

# Tương quan riêng phần: công thức -r^{ij}/sqrt(r^{ii} r^{jj}) = tương quan giữa hai phần dư hồi quy
i, j = COLS.index('Biology'), COLS.index('Medicine')
others = [k for k in range(p) if k not in (i, j)]
A = np.column_stack([np.ones(n), Z[:, others]])
ei = Z[:, i] - A @ np.linalg.lstsq(A, Z[:, i], rcond=None)[0]
ej = Z[:, j] - A @ np.linalg.lstsq(A, Z[:, j], rcond=None)[0]
pc_direct = np.corrcoef(ei, ej)[0, 1]
pc_formula = partial_corr_matrix(R)[i, j]
check(abs(pc_direct - pc_formula) < 1e-10,
      f'Tương quan riêng phần Sinh học–Y học: hồi quy phần dư {pc_direct:.6f} = công thức R^-1 {pc_formula:.6f} '
      f'(tương quan thường r = {R[i, j]:.3f})')

stat, dfree, pv, logdet = bartlett_sphericity(R, n)
check(abs(logdet - np.log(np.prod(np.linalg.eigvalsh(R)))) < 1e-8,
      f'ln|R| = tổng ln(trị riêng) = {logdet:.4f}')

lam, E = eig_desc(R)
check(abs(lam.sum() - p) < 1e-10, f'Tổng trị riêng của R = tr(R) = p = {lam.sum():.6f}')

# Nghiệm PC: tải = tương quan giữa biến và thành phần chính chuẩn hoá (J&W 8-...)
L_pc, psi_pc, _ = pc_factor(R, m)
Y = Z @ E[:, :m]
corr_zy = np.array([[np.corrcoef(Z[:, a], Y[:, b])[0, 1] for b in range(m)] for a in range(p)])
check(np.allclose(np.abs(corr_zy), np.abs(L_pc), atol=1e-10),
      'Tải PC l~_ij = sqrt(lambda_j) e_ij = corr(Z_i, Y_j) (tương quan biến – thành phần chính)')
res_pc = residual(R, L_pc, psi_pc)
check(np.allclose(np.diag(res_pc), 0), 'Nghiệm PC: đường chéo phần dư = 0 (vì psi~ = 1 - h~^2)')
check((res_pc ** 2).sum() <= (lam[m:] ** 2).sum(),
      f'(9-19): tổng bình phương phần dư PC {(res_pc ** 2).sum():.4f} <= sum_(j>m) lambda_j^2 = {(lam[m:] ** 2).sum():.4f}')

# Nghiệm ML
ml = ml_factor(R, m)
L, psi = ml['L'], ml['psi']
D = L.T @ np.diag(1 / psi) @ L
check(np.abs(D - np.diag(np.diag(D))).max() < 1e-10, "Điều kiện duy nhất: L' Psi^-1 L là ma trận chéo")
lr = ml_lr_test(R, L, psi, n)
check(abs(lr['trace'] - p) < 1e-4, f'Tại nghiệm ML: tr(Sigma^-1 R) = {lr["trace"]:.6f} = p')
check(abs(lr['F_full'] - ml['F']) < 1e-8, 'Hàm sai lệch đầy đủ = hàm rút gọn theo Psi: sum_(j>m)(g - ln g - 1)')
check(abs(lr['mult'] - (n - 1 - (2 * p + 4 * m + 5) / 6)) < 1e-12,
      f'Hệ số Bartlett của (9-39): n - 1 - (2p+4m+5)/6 = {lr["mult"]:.3f}')
check(np.allclose(np.diag(residual(R, L, psi)), 0, atol=1e-4),
      f'ML: đường chéo phần dư xấp xỉ 0 (max {np.abs(np.diag(residual(R, L, psi))).max():.1e})')
# Phương trình ML: R Psi^-1 L = L (I + Delta)  (điều kiện dừng của hàm hợp lý)
check(np.allclose(R @ np.diag(1 / psi) @ L, L @ (np.eye(m) + D), atol=1e-4),
      "Phương trình ước lượng ML: R Psi^-1 L = L (I + L'Psi^-1 L)")

# Xoay
Lr, T = varimax(L)
check(np.allclose(T @ T.T, np.eye(m)), 'Ma trận xoay T trực giao: T T\' = I')
check(np.allclose(Lr @ Lr.T, L @ L.T), "L* L*' = L L': phép xoay không đổi Sigma^ => không đổi phần dư, h^2, kiểm định")
check(varimax_criterion(Lr) > varimax_criterion(L),
      f'Tiêu chuẩn varimax tăng: {varimax_criterion(L):.4f} -> {varimax_criterion(Lr):.4f}')
# thử 2000 phép xoay ngẫu nhiên: không phép nào cho V lớn hơn varimax
rng = np.random.default_rng(1)
best_rand = max(varimax_criterion(L @ np.linalg.qr(rng.standard_normal((m, m)))[0]) for _ in range(2000))
check(best_rand <= varimax_criterion(Lr) + 1e-9,
      f'2000 phép xoay trực giao ngẫu nhiên: V lớn nhất {best_rand:.4f} <= V(varimax) {varimax_criterion(Lr):.4f}')

# Điểm nhân tố
F_bart0 = scores_bartlett(Z, L, psi)
C = np.cov(F_bart0, rowvar=False)
check(np.abs(C - np.diag(np.diag(C))).max() < 1e-8 and np.allclose(np.diag(C), 1 + 1 / np.diag(D), atol=1e-6),
      'Điểm Bartlett (tải ML chưa xoay): hiệp phương sai mẫu CHÉO, phương sai = 1 + 1/delta_j (J&W BT 9.16)')
Lr_s, T_s, _, _ = order_and_sign(Lr, T)
F_reg = scores_regression(Z, R, Lr_s)
check(np.allclose(np.cov(F_reg, rowvar=False), Lr_s.T @ np.linalg.solve(R, Lr_s)),
      "Điểm hồi quy: Cov = L*' R^-1 L* (không phải I => các điểm hơi tương quan, phương sai < 1)")
check(np.allclose(F_reg, scores_regression(Z, R, L) @ T_s), 'Điểm theo tải đã xoay = (điểm theo tải chưa xoay) x T')

# ---------------------------------------------------------------- (A) thư viện độc lập
if FactorAnalysis is None:
    dong = '[BỎ QUA] 3 phép so với scikit-learn: chưa cài scikit-learn'
    print(dong)
    out.write(dong + '\n')
else:
    fa = FactorAnalysis(n_components=m, rotation='varimax', svd_method='lapack', max_iter=5000, tol=1e-8,
                        random_state=0).fit(Z)
    L_sk = fa.components_.T
    L_sk, _, _ = order_and_sign(L_sk)
    Lr_ours, _, _ = order_and_sign(Lr)
    L_sk_m, phi = match_factors(Lr_ours, L_sk)
    check(phi.min() > 0.98, f'sklearn FactorAnalysis (ML + varimax) vs cài đặt của nhóm: hệ số Tucker nhỏ nhất {phi.min():.4f}')
    psi_sk = fa.noise_variance_ * (n - 1) / n       # sklearn dùng hiệp phương sai chia n
    check(np.abs(psi_sk - psi).max() < 0.02,
          f'Phương sai đặc thù: lệch lớn nhất so với sklearn {np.abs(psi_sk - psi).max():.4f}')
    check(abs(np.abs(L_sk_m).max(1).mean() - np.abs(Lr_ours).max(1).mean()) < 0.02,
          'Độ lớn hệ số tải chính gần như trùng với sklearn')

print(f'\nTổng số lỗi: {n_fail}')
out.write(f'\nTổng số lỗi: {n_fail}\n')
out.close()
sys.exit(1 if n_fail else 0)
