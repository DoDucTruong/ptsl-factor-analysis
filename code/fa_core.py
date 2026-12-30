# -*- coding: utf-8 -*-
"""
fa_core.py — Các thuật toán phân tích nhân tố, cài đặt TRỰC TIẾP từ công thức
trong Johnson & Wichern, "Applied Multivariate Statistical Analysis", 6th ed.,
Chương 9 (ký hiệu (9-xx) là số hiệu công thức trong sách).

Chỉ dùng numpy + scipy, không dùng thư viện phân tích nhân tố "hộp đen",
để mỗi dòng đều giải thích được bằng lý thuyết.

Quy ước: dữ liệu X có n dòng (quan sát) và p cột (biến).
         R là ma trận tương quan mẫu p x p, m là số nhân tố chung.
"""
from itertools import combinations

import numpy as np
from scipy import stats
from scipy.optimize import minimize, minimize_scalar, linear_sum_assignment


# ---------------------------------------------------------------------------
# 0. Chuẩn hoá và ma trận tương quan
# ---------------------------------------------------------------------------
def standardize(X):
    """z_ij = (x_ij - xbar_j) / s_j, với s_j là độ lệch chuẩn mẫu (chia n-1).
    Ma trận hiệp phương sai mẫu của Z chính là ma trận tương quan R của X.
    CHÚ Ý: chuẩn hoá chỉ đưa về trung bình 0, phương sai 1 — KHÔNG biến dữ liệu
    thành phân phối chuẩn."""
    X = np.asarray(X, dtype=float)
    return (X - X.mean(0)) / X.std(0, ddof=1)


def corr(X):
    """Ma trận tương quan mẫu R = D^{-1/2} S D^{-1/2}."""
    return np.corrcoef(np.asarray(X, dtype=float), rowvar=False)


def tuong_quan_da_chuoi(X):
    """Ma trận tương quan đa chuỗi (polychoric), ước lượng hai bước (Olsson, 1979).
    Coi mỗi câu trả lời thứ bậc là một biến chuẩn bị cắt tại các ngưỡng. Bước 1: ngưỡng lấy từ tần suất tích luỹ
    của từng biến. Bước 2: với từng cặp, tìm rho làm cực đại hàm hợp lý của bảng tần số hai chiều.
    Hàm phân phối chuẩn hai chiều tính theo  Phi2(h, k; rho) = Phi(h) Phi(k) + tích phân từ 0 tới rho của mật độ
    phi2(h, k; t) dt, bằng cầu phương Gauss-Legendre."""
    X = np.asarray(X)
    n, p = X.shape
    nut, tl = np.polynomial.legendre.leggauss(24)
    muc, nguong = [], []
    for j in range(p):
        u, dem = np.unique(X[:, j], return_counts=True)
        muc.append(u)
        nguong.append(np.r_[-8.0, stats.norm.ppf(np.cumsum(dem)[:-1] / n), 8.0])       # +-8 thay cho vô cực
    C = np.eye(p)
    for i, j in combinations(range(p), 2):
        N = np.array([[np.sum((X[:, i] == a) & (X[:, j] == b)) for b in muc[j]] for a in muc[i]])
        h, k = np.meshgrid(nguong[i], nguong[j], indexing='ij')
        goc = stats.norm.cdf(h) * stats.norm.cdf(k)
        h, k = h[..., None], k[..., None]

        def tru_log_hop_ly(rho):
            t = rho * (nut + 1) / 2
            mat_do = np.exp(-(h * h - 2 * t * h * k + k * k) / (2 * (1 - t * t))) / (2 * np.pi * np.sqrt(1 - t * t))
            P = goc + (mat_do * tl * rho / 2).sum(-1)
            o = P[1:, 1:] - P[:-1, 1:] - P[1:, :-1] + P[:-1, :-1]                      # xác suất của từng ô
            return -np.sum(N * np.log(np.maximum(o, 1e-12)))

        C[i, j] = C[j, i] = minimize_scalar(tru_log_hop_ly, bounds=(-0.95, 0.95), method='bounded',
                                            options=dict(xatol=1e-5)).x
    return C


def eig_desc(A):
    """Trị riêng / vectơ riêng của ma trận đối xứng, sắp giảm dần."""
    w, V = np.linalg.eigh(A)
    idx = np.argsort(w)[::-1]
    return w[idx], V[:, idx]


# ---------------------------------------------------------------------------
# 1. Kiểm tra tính phù hợp của dữ liệu
# ---------------------------------------------------------------------------
def bartlett_sphericity(R, n):
    """Kiểm định cầu Bartlett (1950):  H0: ma trận tương quan tổng thể = I
    (các biến không tương quan => không có gì để phân tích nhân tố).
    Thống kê  chi2 = -(n - 1 - (2p+5)/6) * ln|R|,  bậc tự do p(p-1)/2."""
    p = R.shape[0]
    sign, logdet = np.linalg.slogdet(R)
    stat = -(n - 1 - (2 * p + 5) / 6.0) * logdet
    df = p * (p - 1) / 2
    return stat, df, stats.chi2.sf(stat, df), logdet


def partial_corr_matrix(R):
    """Tương quan riêng phần của từng cặp biến khi đã loại ảnh hưởng của
    p-2 biến còn lại:  a_ij = -r^{ij} / sqrt(r^{ii} r^{jj}),
    với r^{ij} là phần tử của R^{-1} (ma trận 'anti-image')."""
    Ri = np.linalg.inv(R)
    d = np.sqrt(np.diag(Ri))
    A = -Ri / np.outer(d, d)
    np.fill_diagonal(A, 1.0)
    return A


def kmo(R):
    """Chỉ số Kaiser-Meyer-Olkin:
        KMO = sum_{i!=j} r_ij^2 / ( sum_{i!=j} r_ij^2 + sum_{i!=j} a_ij^2 )
    a_ij: tương quan riêng phần. Nếu các biến chia sẻ nhân tố chung thì
    tương quan riêng phần nhỏ so với tương quan thường => KMO gần 1.
    MSA_j (KMO riêng cho biến j) dùng cùng công thức nhưng chỉ lấy cột j."""
    A = partial_corr_matrix(R)
    R0, A0 = R.copy(), A.copy()
    np.fill_diagonal(R0, 0.0)
    np.fill_diagonal(A0, 0.0)
    r2, a2 = R0 ** 2, A0 ** 2
    total = r2.sum() / (r2.sum() + a2.sum())
    msa = r2.sum(0) / (r2.sum(0) + a2.sum(0))
    return total, msa


def mahalanobis_sq(X):
    """Khoảng cách Mahalanobis bình phương d_j^2 = (x_j - xbar)' S^{-1} (x_j - xbar)
    (J&W mục 4.6). Nếu X ~ N_p thì d_j^2 xấp xỉ chi2_p."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(0)
    Si = np.linalg.inv(np.cov(X, rowvar=False))
    return np.einsum('ij,jk,ik->i', Xc, Si, Xc)


# ---------------------------------------------------------------------------
# 2. Chọn số nhân tố
# ---------------------------------------------------------------------------
def parallel_analysis(n, p, reps=1000, q=95, seed=2026):
    """Phân tích song song (Horn, 1965): sinh `reps` bộ dữ liệu ngẫu nhiên
    N(0, I) cùng kích thước n x p, tính trị riêng của ma trận tương quan.
    Dù tổng thể KHÔNG có nhân tố nào, trị riêng mẫu lớn nhất vẫn > 1 do
    sai số lấy mẫu. Chỉ giữ nhân tố có trị riêng thật vượt ngưỡng phân vị q%."""
    rng = np.random.default_rng(seed)
    ev = np.empty((reps, p))
    for r in range(reps):
        Z = rng.standard_normal((n, p))
        ev[r] = np.sort(np.linalg.eigvalsh(np.corrcoef(Z, rowvar=False)))[::-1]
    return np.percentile(ev, q, axis=0), ev.mean(0)


# ---------------------------------------------------------------------------
# 3a. Phương pháp thành phần chính (principal component solution)
# ---------------------------------------------------------------------------
def pc_factor(R, m):
    """(9-15)  L~ = [ sqrt(l1) e1 | ... | sqrt(lm) em ]
       (9-17)  h~_i^2 = sum_j l~_ij^2         (tính cộng đồng)
       (9-16)  psi~_i = r_ii - h~_i^2 = 1 - h~_i^2   (phương sai đặc thù)
    Dấu của mỗi cột được chọn sao cho tổng cột dương (dấu của nhân tố là tuỳ ý:
    đổi F_j -> -F_j và cột j của L -> -cột j thì LL' không đổi)."""
    lam, E = eig_desc(R)
    L = E[:, :m] * np.sqrt(lam[:m])
    L = L * np.where(L.sum(0) < 0, -1.0, 1.0)
    h2 = (L ** 2).sum(1)
    psi = np.diag(R) - h2
    return L, psi, lam


# ---------------------------------------------------------------------------
# 3b. Phương pháp hợp lý cực đại (maximum likelihood)
# ---------------------------------------------------------------------------
def _ml_loadings_given_psi(R, psi, m):
    """Với Psi cố định, L tối ưu (Lawley; Joreskog 1967):
    R* = Psi^{-1/2} R Psi^{-1/2} có trị riêng g1>=...>=gp, vectơ riêng w_j;
    L = Psi^{1/2} [w_1 ... w_m] diag(sqrt(g_j - 1)).
    Khi đó L' Psi^{-1} L = diag(g_j - 1) là ma trận CHÉO — đúng điều kiện
    duy nhất (9-26) của J&W."""
    s = np.sqrt(psi)
    Rstar = R / np.outer(s, s)
    g, W = eig_desc(Rstar)
    L = s[:, None] * W[:, :m] * np.sqrt(np.maximum(g[:m] - 1.0, 0.0))
    return L, g


def ml_factor(R, m, lower=0.005, start=None):
    """Ước lượng hợp lý cực đại (Result 9.1) cho mô hình Sigma = LL' + Psi,
    giả sử X ~ N_p. Cực đại hoá hàm hợp lý  <=>  cực tiểu hoá hàm sai lệch
        F(L,Psi) = ln|Sigma| - ln|R| + tr(Sigma^{-1} R) - p .
    Thay L tối ưu theo Psi vào, F chỉ còn phụ thuộc Psi:
        F(Psi) = sum_{j>m} ( g_j - ln g_j - 1 ),
    rồi cực tiểu theo psi_i trên [lower, 1] (L-BFGS-B), giống hàm factanal của R.
    Chặn dưới 0.005 để tránh psi_i = 0 (trường hợp Heywood)."""
    p = R.shape[0]
    if start is None:                      # điểm khởi đầu chuẩn của factanal
        start = (1 - 0.5 * m / p) / np.diag(np.linalg.inv(R))

    def obj(psi):
        s = np.sqrt(psi)
        g = np.sort(np.linalg.eigvalsh(R / np.outer(s, s)))[::-1][m:]
        return np.sum(g - np.log(g) - 1.0)

    def grad(psi):
        L, _ = _ml_loadings_given_psi(R, psi, m)
        G = L @ L.T + np.diag(psi) - R
        return np.diag(G) / psi ** 2

    res = minimize(obj, start, jac=grad, method='L-BFGS-B',
                   bounds=[(lower, 1.0)] * p,
                   options=dict(maxiter=10000, ftol=1e-14, gtol=1e-10))
    psi = res.x
    L, g = _ml_loadings_given_psi(R, psi, m)
    L = L * np.where(L.sum(0) < 0, -1.0, 1.0)
    return dict(L=L, psi=psi, F=res.fun, converged=bool(res.success),
                n_iter=int(res.nit), heywood=bool(np.any(psi <= lower + 1e-6)))


def ml_lr_test(R, L, psi, n):
    """Kiểm định tỉ số hợp lý mẫu lớn (9-39) với hiệu chỉnh Bartlett:
        H0: Sigma = LL' + Psi (m nhân tố là đủ)  vs  H1: Sigma bất kỳ.
        chi2 = (n - 1 - (2p + 4m + 5)/6) * ln( |L L' + Psi| / |R| )
        bậc tự do  nu = [ (p - m)^2 - p - m ] / 2 ,  cần nu > 0  (9-40).
    Tại nghiệm ML: tr(Sigma^{-1} R) = p nên ln|Sigma|/|R| đúng bằng F."""
    p, m = L.shape
    Sig = L @ L.T + np.diag(psi)
    ld_sig = np.linalg.slogdet(Sig)[1]
    ld_R = np.linalg.slogdet(R)[1]
    trace_term = np.trace(np.linalg.solve(Sig, R))
    F_full = ld_sig - ld_R + trace_term - p
    mult = n - 1 - (2 * p + 4 * m + 5) / 6.0
    stat = mult * (ld_sig - ld_R)
    df = ((p - m) ** 2 - p - m) / 2
    pval = stats.chi2.sf(stat, df) if df > 0 else np.nan
    rmsea = np.sqrt(max(stat - df, 0.0) / (df * (n - 1))) if df > 0 else np.nan
    return dict(stat=stat, df=df, p=pval, mult=mult, trace=trace_term,
                F_full=F_full, lnratio=ld_sig - ld_R, rmsea=rmsea)


# ---------------------------------------------------------------------------
# 3c. Ma trận phần dư
# ---------------------------------------------------------------------------
def residual(R, L, psi):
    """(9-18) Ma trận phần dư  R - (L L' + Psi).  Đường chéo = 0 với PC,
    xấp xỉ 0 với ML. Phần tử ngoài đường chéo càng nhỏ, mô hình càng khớp."""
    return R - L @ L.T - np.diag(psi)


def rmsr(Res):
    """Căn trung bình bình phương các phần dư NGOÀI đường chéo."""
    p = Res.shape[0]
    off = Res[~np.eye(p, dtype=bool)]
    return float(np.sqrt(np.mean(off ** 2)))


# ---------------------------------------------------------------------------
# 4. Xoay nhân tố
# ---------------------------------------------------------------------------
def varimax_criterion(L):
    """Tiêu chuẩn varimax (9-45):
        V = (1/p) sum_j [ sum_i l~_ij^4 - (sum_i l~_ij^2)^2 / p ],
    l~_ij = l_ij / h_i (chuẩn hoá theo hàng — Kaiser normalization).
    V ∝ tổng phương sai của các BÌNH PHƯƠNG hệ số tải trong từng cột:
    V lớn  <=>  mỗi cột có vài hệ số rất lớn, còn lại gần 0 (cấu trúc đơn giản)."""
    p = L.shape[0]
    Lt = L / np.sqrt((L ** 2).sum(1, keepdims=True))
    return float(((Lt ** 4).sum(0) - (Lt ** 2).sum(0) ** 2 / p).sum() / p)


def varimax(L, normalize=True, eps=1e-10, max_iter=1000):
    """Tìm ma trận trực giao T (T T' = I) cực đại hoá V(L T).
    Thuật toán lặp SVD (Kaiser 1958; giống stats::varimax của R):
      B = L~' ( Z^3 - Z diag(1'Z^2)/p ),  Z = L~ T ;  B = U D V'  =>  T = U V'.
    Trả về L* = L T và T. Vì T trực giao: L*L*' = L T T' L' = LL'
    => tính cộng đồng, Psi, phần dư, tổng phương sai giải thích KHÔNG đổi."""
    p, k = L.shape
    if k < 2:
        return L.copy(), np.eye(k)
    h = np.sqrt((L ** 2).sum(1, keepdims=True)) if normalize else np.ones((p, 1))
    A = L / h
    T = np.eye(k)
    d = 0.0
    for _ in range(max_iter):
        Z = A @ T
        B = A.T @ (Z ** 3 - Z @ np.diag((Z ** 2).sum(0)) / p)
        U, s, Vt = np.linalg.svd(B)
        T = U @ Vt
        d_old, d = d, s.sum()
        if d < d_old * (1 + eps):
            break
    return (A @ T) * h, T


def xoay_tung_cap(L, eps=1e-8, toi_da=100):
    """Trong mặt phẳng (F_j, F_k), với x, y là hai cột đã chia cho h_i:
         u = x^2 - y^2, v = 2xy, A = sum u, B = sum v, C = sum(u^2 - v^2), D = 2 sum uv,
         tan 4phi = (D - 2AB/p) / (C - (A^2 - B^2)/p)   (góc phần tư lấy theo dấu tử và mẫu)
         x' = x cos phi + y sin phi,  y' = -x sin phi + y cos phi.
    Lặp hết 15 cặp là một vòng; dừng khi mọi góc của vòng đều dưới eps."""
    p_, m_ = L.shape
    h = np.sqrt((L ** 2).sum(1, keepdims=True))
    G, T = L / h, np.eye(m_)
    vong = []
    for _ in range(toi_da):
        ghi = []
        for j, k in combinations(range(m_), 2):
            x, y = G[:, j], G[:, k]
            u, v = x * x - y * y, 2 * x * y
            A, B, C, D = u.sum(), v.sum(), (u * u - v * v).sum(), 2 * (u * v).sum()
            tu, mau = D - 2 * A * B / p_, C - (A * A - B * B) / p_
            phi = np.arctan2(tu, mau) / 4
            Q = np.eye(m_)
            Q[j, j] = Q[k, k] = np.cos(phi)
            Q[j, k], Q[k, j] = -np.sin(phi), np.sin(phi)
            V0 = varimax_criterion(G * h)
            G, T = G @ Q, T @ Q
            V1 = varimax_criterion(G * h)
            assert V1 >= V0 - 1e-12, 'V phải không giảm'
            ghi.append(dict(cap=(j + 1, k + 1), A=A, B=B, C=C, D=D, tu=tu, mau=mau,
                            goc=np.degrees(phi), V=V1))
        vong.append(ghi)
        if max(abs(g['goc']) for g in ghi) < np.degrees(eps):
            break
    return G * h, T, vong


def promax(L, power=4):
    """Phép xoay XIÊN promax (Hendrickson & White 1964; như stats::promax):
    xoay varimax, lấy 'đích' Q = L*|L*|^{power-1} rồi hồi quy để tìm U.
    Ma trận tương quan giữa các nhân tố  Phi = (U'U)^{-1}.
    (Chỉ dùng để KIỂM TRA giả thiết các nhân tố gần không tương quan.)"""
    Lv, Tv = varimax(L)
    Q = Lv * np.abs(Lv) ** (power - 1)
    U = np.linalg.lstsq(Lv, Q, rcond=None)[0]
    d = np.diag(np.linalg.inv(U.T @ U))
    U = U @ np.diag(np.sqrt(d))
    Lp = Lv @ U
    Ufull = Tv @ U
    Phi = np.linalg.inv(Ufull.T @ Ufull)
    return Lp, Phi


def order_and_sign(L, T=None):
    """Sắp các cột theo tổng bình phương hệ số tải giảm dần và đổi dấu để
    hệ số lớn nhất (theo trị tuyệt đối) của mỗi cột là dương.
    Áp dụng CÙNG phép hoán vị/đổi dấu cho T để vẫn có L* = L T."""
    ss = (L ** 2).sum(0)
    idx = np.argsort(ss)[::-1]
    L2 = L[:, idx].copy()
    sgn = np.sign(L2[np.abs(L2).argmax(0), np.arange(L2.shape[1])])
    L2 = L2 * sgn
    if T is None:
        return L2, idx, sgn
    return L2, T[:, idx] * sgn, idx, sgn


# ---------------------------------------------------------------------------
# 5. Điểm nhân tố
# ---------------------------------------------------------------------------
def scores_regression(Z, R, L):
    """Phương pháp hồi quy (9-58):  f^_j = L_z' R^{-1} z_j .
    Xuất phát từ E(F | x) = L' Sigma^{-1} (x - mu) khi (F, eps) chuẩn đồng thời
    (9-53); dùng R thay cho Sigma^ để giảm ảnh hưởng nếu chọn sai m."""
    return Z @ np.linalg.solve(R, L)


def scores_bartlett(Z, L, psi):
    """Bình phương tối thiểu có trọng số (Bartlett) (9-50):
        f^_j = (L' Psi^{-1} L)^{-1} L' Psi^{-1} z_j ,
    cực tiểu hoá sum_i eps_i^2 / psi_i : biến nào có phương sai đặc thù nhỏ
    (đo nhân tố 'chính xác' hơn) thì được tin cậy nhiều hơn."""
    W = L / psi[:, None]                    # Psi^{-1} L
    return Z @ W @ np.linalg.inv(L.T @ W)


def scores_ols(Z, L):
    """Bình phương tối thiểu thường (9-51), dùng với nghiệm PC:
    f^_j = (L'L)^{-1} L' z_j  (coi mọi psi_i bằng nhau)."""
    return Z @ L @ np.linalg.inv(L.T @ L)


# ---------------------------------------------------------------------------
# 6. Công cụ đánh giá
# ---------------------------------------------------------------------------
def congruence(A, B):
    """Hệ số tương đồng Tucker giữa các cột của A và B:
    phi(x, y) = sum x y / sqrt(sum x^2 sum y^2).  >= 0.95: coi như trùng;
    0.85–0.94: tương đồng khá (Lorenzo-Seva & ten Berge, 2006)."""
    num = A.T @ B
    den = np.sqrt(np.outer((A ** 2).sum(0), (B ** 2).sum(0)))
    return num / den


def match_factors(Lref, L):
    """Ghép từng nhân tố của L với nhân tố tương ứng của Lref (thuật toán
    Hungarian trên |phi|), đổi dấu cho khớp. Trả về L đã sắp lại và phi."""
    C = congruence(Lref, L)
    r, c = linear_sum_assignment(-np.abs(C))
    Lm = L[:, c] * np.sign(C[r, c])
    return Lm, np.abs(C[r, c])
