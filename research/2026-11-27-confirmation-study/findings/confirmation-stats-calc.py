import numpy as np
from scipy import stats
from scipy.special import ndtr
rng = np.random.default_rng(20261127)
N = 104; n1 = n0 = 52
z = 1.959964
Y = np.r_[np.ones(n1, int), np.zeros(n0, int)]


def ba_normal_ci(ba):
    v = 0.25 * (ba * (1 - ba) / n1 + ba * (1 - ba) / n0) * 4 / 4
    # BA=(sens+spec)/2, var = (1/4)(se(1-se)/n1 + sp(1-sp)/n0), sens=spec=ba
    v = 0.25 * (ba * (1 - ba) / n1 + ba * (1 - ba) / n0)
    se = v ** .5
    return se, 2 * z * se


def auc_from_ba(ba):  # equal-variance binormal: BA=Phi(d/2), AUC=Phi(d/sqrt2)
    d = 2 * stats.norm.ppf(ba)
    return d, ndtr(d / np.sqrt(2))


def hanley_mcneil(auc, n1, n0):
    q1 = auc / (2 - auc); q2 = 2 * auc ** 2 / (1 + auc)
    v = (auc * (1 - auc) + (n1 - 1) * (q1 - auc ** 2) + (n0 - 1) * (q2 - auc ** 2)) / (n1 * n0)
    return v ** .5


def auc_fast(s, y):
    r = stats.rankdata(s); a = y.sum(); b = len(y) - a
    return (r[y == 1].sum() - a * (a + 1) / 2) / (a * b)


print("== (a) precision, n=104, 52/52 ==")
for ba in (0.60, 0.65, 0.69):
    se, w = ba_normal_ci(ba)
    d, auc = auc_from_ba(ba); seA = hanley_mcneil(auc, n1, n0)
    B = 150; wb = []; wa = []
    for _ in range(B):
        s = rng.normal(0, 1, N) + d * Y
        pred = (s > d / 2).astype(int)
        bas = []; aucs = []
        for b in range(300):
            idx = np.r_[rng.integers(0, n1, n1), rng.integers(n1, N, n0)]
            yy = Y[idx]; ss = s[idx]; pp = pred[idx]
            bas.append((pp[yy == 1].mean() + (1 - pp[yy == 0].mean())) / 2)
            aucs.append(auc_fast(ss, yy))
        lo, hi = np.percentile(bas, [2.5, 97.5]); wb.append(hi - lo)
        lo, hi = np.percentile(aucs, [2.5, 97.5]); wa.append(hi - lo)
    print(f"BA={ba}: normal SE={se:.4f} CI width={w:.3f} (+-{w/2:.3f}); AUC(binormal)={auc:.3f} HM SE={seA:.4f} width={2*z*seA:.3f}; "
          f"strat-bootstrap sim mean width BA={np.mean(wb):.3f} AUC={np.mean(wa):.3f}")

print("\n== H1 power: one-sided test of BA>0.5, normal approx under null SE, 52/52 ==")
se0 = (0.25 * (0.25 / n1 + 0.25 / n0)) ** .5
print(f"null SE of BA = {se0:.4f}")
for ba in (0.55, 0.60, 0.65, 0.69):
    for alpha in (0.05, 0.025):
        R = 20000
        sens = rng.binomial(n1, ba, R) / n1; spec = rng.binomial(n0, ba, R) / n0
        obs = (sens + spec) / 2
        pw = np.mean((obs - 0.5) / se0 > stats.norm.ppf(1 - alpha))
        print(f"true BA={ba} alpha(one-sided)={alpha}: power={pw:.3f}")


def ba_perm_p(pred, y, nperm=1000):
    obs = (pred[y == 1].mean() + 1 - pred[y == 0].mean()) / 2
    cnt = 0
    for _ in range(nperm):
        yp = rng.permutation(y)
        b = (pred[yp == 1].mean() + 1 - pred[yp == 0].mean()) / 2
        cnt += b >= obs - 1e-12
    return (cnt + 1) / (nperm + 1)


R = 300; rp = 0; t1p = 0; t1n = 0
for _ in range(R):
    pred = np.r_[(rng.random(n1) < 0.65).astype(int), (rng.random(n0) < 0.35).astype(int)]
    rp += ba_perm_p(pred, Y, 500) <= 0.025
    pred0 = (rng.random(N) < 0.5).astype(int)
    t1p += ba_perm_p(pred0, Y, 500) <= 0.025
    obs = (pred0[Y == 1].mean() + 1 - pred0[Y == 0].mean()) / 2
    t1n += (obs - .5) / se0 > 1.96
print(f"label-permutation test: power at true BA .65 (a=.025 one-sided)={rp/R:.3f}; null type I perm={t1p/R:.3f} normal={t1n/R:.3f} (R={R})")

print("\n== (b) paired power: true BA diff 0.05 (accuracy diff = BA diff with balanced classes) ==")


def mcnemar_exact(b, c):
    n = b + c
    if n == 0: return 1.0, 1.0
    p = min(1, 2 * stats.binom.cdf(min(b, c), n, .5))
    midp = p - stats.binom.pmf(b, n, .5)
    return p, midp


def sim_paired(D, delta=0.05, R=6000, alpha=0.05):
    p10 = (D + delta) / 2; p01 = (D - delta) / 2
    pe = pm = 0
    for _ in range(R):
        b, c, _x = rng.multinomial(N, [p10, p01, 1 - D])
        p, mp = mcnemar_exact(b, c); pe += p < alpha; pm += mp < alpha
    return pe / R, pm / R


for D in (0.20, 0.25, 0.30, 0.35):
    pe, pm = sim_paired(D); te, tm = sim_paired(D, delta=0.0)
    print(f"discordance={D}: power exact McNemar={pe:.3f} mid-p={pm:.3f}; type I (delta=0) exact={te:.3f} mid-p={tm:.3f}")


def paired_boot_power(D, delta=0.05, R=300, B=400):
    rej = 0
    p10 = (D + delta) / 2; p01 = (D - delta) / 2
    for _ in range(R):
        out = rng.choice(3, size=N, p=[p10, p01, 1 - D])
        d = np.where(out == 0, 1, np.where(out == 1, -1, 0)).astype(float)  # per-participant correctness difference
        diffs = np.empty(B)
        for k in range(B):
            i1 = rng.integers(0, n1, n1); i0 = rng.integers(n1, N, n0)
            diffs[k] = (d[i1].mean() + d[i0].mean()) / 2
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rej += (lo > 0) or (hi < 0)
    return rej / R


for D in (0.20, 0.30):
    print(f"discordance={D}: paired class-stratified bootstrap 95% pct CI excludes 0 (two-sided) power={paired_boot_power(D):.3f}")

print("one-sided exact McNemar alpha=.025:")
for D in (0.20, 0.30):
    p10 = (D + .05) / 2; p01 = (D - .05) / 2; rej = 0; R = 6000
    for _ in range(R):
        b, c, _x = rng.multinomial(N, [p10, p01, 1 - D])
        n = b + c
        rej += (b > c) and (stats.binom.sf(b - 1, n, .5) < 0.025)
    print(f"  D={D}: power={rej/R:.3f}")


def delong(s1, s2, y):
    pos = y == 1; neg = ~pos; m = pos.sum(); n = neg.sum()
    V10 = []; V01 = []; aucs = []
    for s in (s1, s2):
        x = s[pos]; yv = s[neg]
        psi = (x[:, None] > yv[None, :]).astype(float) + 0.5 * (x[:, None] == yv[None, :])
        v10 = psi.mean(1); v01 = psi.mean(0)
        V10.append(v10); V01.append(v01); aucs.append(v10.mean())
    S = np.cov(np.array(V10)) / m + np.cov(np.array(V01)) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    return aucs[0] - aucs[1], (aucs[0] - aucs[1]) / np.sqrt(var)


print("\nDeLong power (binormal, within-class score correlation rho), two-sided alpha=.05")
for ba1, ba2 in ((0.645, 0.595), (0.69, 0.64)):
    d1 = 2 * stats.norm.ppf(ba1); d2 = 2 * stats.norm.ppf(ba2)
    a1 = ndtr(d1 / np.sqrt(2)); a2 = ndtr(d2 / np.sqrt(2))
    for rho in (0.3, 0.5, 0.7):
        R = 1000; rej = 0; t1 = 0
        cov = [[1, rho], [rho, 1]]
        for _ in range(R):
            e = rng.multivariate_normal([0, 0], cov, N)
            s = e + np.outer(Y, [d1, d2]); rej += abs(delong(s[:, 0], s[:, 1], Y)[1]) > z
            s0 = e + np.outer(Y, [d2, d2]); t1 += abs(delong(s0[:, 0], s0[:, 1], Y)[1]) > z
        print(f"BA {ba1} vs {ba2} (AUC {a1:.3f} vs {a2:.3f}, diff {a1-a2:.3f}) rho={rho}: DeLong power={rej/R:.3f}, type I={t1/R:.3f}")

print("\n== (c) design effect ==")
sizes = np.array([5, 6, 8, 10, 10, 12, 12, 13, 14, 14]); sizes = np.round(sizes * N / sizes.sum()).astype(int); sizes[-1] += N - sizes.sum()
print("assumed site sizes", sizes.tolist(), sizes.sum())
mbar = (sizes ** 2).sum() / sizes.sum()
for icc in (0.0, 0.02, 0.05, 0.10):
    print(f"ICC={icc}: DEFF=1+(m-1)ICC={1+(mbar-1)*icc:.2f}, CI width inflation x{np.sqrt(1+(mbar-1)*icc):.2f}")


def sim_cov(icc, R=400, B=300, p=0.65):
    k = (1 / icc - 1) if icc > 0 else None
    cp = cc = 0; wp = []; wc = []
    for _ in range(R):
        ps = rng.beta(p * k, (1 - p) * k, len(sizes)) if icc > 0 else np.full(len(sizes), p)
        out = [rng.random(s) < q for s, q in zip(sizes, ps)]
        allv = np.concatenate(out)
        bp = [allv[rng.integers(0, N, N)].mean() for _ in range(B)]
        bc = []
        for _ in range(B):
            ii = rng.integers(0, len(sizes), len(sizes))
            bc.append(np.concatenate([out[i] for i in ii]).mean())
        lp = np.percentile(bp, [2.5, 97.5]); lc = np.percentile(bc, [2.5, 97.5])
        cp += lp[0] <= p <= lp[1]; cc += lc[0] <= p <= lc[1]
        wp.append(lp[1] - lp[0]); wc.append(lc[1] - lc[0])
    return cp / R, cc / R, np.mean(wp), np.mean(wc)


for icc in (0.0, 0.05, 0.15):
    a, b_, wp, wc = sim_cov(icc)
    print(f"ICC={icc}: coverage participant-bootstrap={a:.3f} (width {wp:.3f}); site-cluster bootstrap, 10 sites={b_:.3f} (width {wc:.3f})")

print("\n== (f) prevalence invariance (sens .70, spec .65) ==")
sens, spec = 0.7, 0.65
for prev in (0.3, 0.45, 0.5, 0.55, 0.7):
    print(f"prev={prev}: accuracy={prev*sens+(1-prev)*spec:.3f}, BA={(sens+spec)/2:.3f}")
