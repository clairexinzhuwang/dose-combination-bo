"""cKG with another model of the continuous efficacy outcome (Tables S17 and S18). The toxicity model, safety rules, M, recommendation and random outcomes
are imported unchanged from ../design_fix_20261220, so that a trial is paired with the trial of the Gaussian process with the same number. The acquisition function
(H = 100) is repeated below, because its expectation depends on the model.

Outcome model: y = e(d) + noise, noise ~ N(0, s2).
  A0  Gaussian process, all parameters estimated, s2 then treated as known (the design of the paper)
  AT  as A0, but s2 unknown given the estimated ratio of kernel variance to s2: posterior and predictive distributions are Student t
  B   as A0, with every correlation between combinations set to zero
  D1  normal model: e(d) given s2 ~ N(c, s2 / n0) independently, p(s2) proportional to 1 / s2, one s2 for all combinations, n0 = 1, c estimated by
      generalized least squares
  D0  as D1 with n0 = 0.01
Look-ahead: for one further cohort of two at j, the posterior means move along lines in one standardized variable, normal (A0, B) or Student t with as many
degrees of freedom as outcomes (AT, D1, D0); the expected maximum of the lines is exact over their upper envelope."""
import math, os, sys
sys.dont_write_bytecode = True
from pathlib import Path
HERE = Path(__file__).resolve().parent; R2 = HERE.parent; D = R2 / "design_fix_20261220"; sys.path.insert(0, str(D))
import numpy as np
from scipy.linalg import cho_solve
from scipy.special import stdtr, gammaln
import run_fix as RF, run_formal as FM, engine_split_v3 as V, engine_online_nb as NB   # noqa: E402
C, E, CK = V.C, V.E, FM.CK; Base = C.Eff; _prev = C.scores; RULE = "cKG-NM-H100"
MAIN = ["CB12-S12", "CANCER", "CB12-S4", "OSA-severe", "OSA-mild"]; REST = [n for n in RF.SET if n not in MAIN and n != "CB12-S9"]
ARMS = ("A0", "AT", "B", "D1", "D0")


# ---------------------------------------------------------------- E max of lines a_i + b_i T
def t_pdf(x, nu): return np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2) - .5 * math.log(nu * math.pi) - (nu + 1) / 2 * np.log1p(np.asarray(x, float) ** 2 / nu))


def t_lines(a, b, nu):
    """E max_i (a_i + b_i T), T ~ Student t with nu > 1 degrees of freedom; the envelope is that of C.kg_lines, the integrals over its pieces are
    F(c') - F(c) and G(c) - G(c'), G(c) = (nu + c^2) / (nu - 1) f(c)."""
    if nu is None or np.isinf(nu): return C.kg_lines(a, b)
    if nu <= 1: raise ValueError("expectation undefined for nu <= 1")
    o = np.lexsort((a, b)); a, b = a[o], b[o]; keep = np.r_[b[1:] > b[:-1], True]; a, b = a[keep], b[keep]; idx, c = [0], [-np.inf]
    for i in range(1, len(a)):
        while idx:
            x = (a[idx[-1]] - a[i]) / (b[i] - b[idx[-1]])
            if x <= c[-1]: idx.pop(); c.pop()
            else: break
        if not idx: x = -np.inf
        idx.append(i); c.append(x)
    c = np.array(c + [np.inf]); a, b = a[idx], b[idx]; P = stdtr(nu, c); fin = np.isfinite(c); G = np.zeros(len(c)); G[fin] = (nu + c[fin] ** 2) / (nu - 1) * t_pdf(c[fin], nu)
    return float(a @ np.diff(P) - b @ np.diff(G))


# ---------------------------------------------------------------- efficacy models; each gives mu, cov, sd, noise_var, theta, refit, and nv, df by combination
def where_on_grid(X):
    X = np.asarray(X, float); i = np.argmin(((X[:, None, :] - E.G[None, :, :]) ** 2).sum(2), 1); assert np.allclose(E.G[i], X); return i


class A0(Base):
    def __init__(self, X, y, theta0=None): Base.__init__(self, X, y, theta0); self._std(None)

    def _std(self, nu): self.nv = np.full(E.NG, self.noise_var); self.df = np.full(E.NG, np.inf if nu is None else float(nu))

    def _unknown_variance(self):
        """s2 unknown given the ratio: posterior scale of s2 = (y - c)' R^{-1} (y - c) / N in units of the plug-in estimate, N degrees of freedom."""
        r = self.ys - self.c; f = float(r @ self.alpha) / len(r); self.cov = self.cov * f; self.sd = self.sd * math.sqrt(f); self.noise_var *= f; self.f = f; self._std(len(r))


class AT(A0):
    def __init__(self, X, y, theta0=None): Base.__init__(self, X, y, theta0); self._unknown_variance()


class B(A0):
    """A0 with the correlation between different combinations set to zero; the lengthscales drop out of the model."""
    def _negobj(self, th):
        _, var, nz, c = self._unpack(th); n = len(self.ys); S = self._same; K = var * S; Ky = K + nz * np.eye(n)
        try: L = np.linalg.cholesky(Ky)
        except np.linalg.LinAlgError: return 1e10, np.zeros_like(th)
        r = self.ys - c; al = cho_solve((L, True), r); ll = -.5 * r @ al - np.sum(np.log(np.diag(L))) - .5 * n * math.log(2 * math.pi)
        lp = E._lgamma_pdf(var, *E.OS_PRIOR) + E._lgamma_pdf(nz, *E.NZ_PRIOR); Q = np.outer(al, al) - cho_solve((L, True), np.eye(n)); g = np.zeros(5)
        g[2] = .5 * np.sum(Q * K) + (E.OS_PRIOR[0] - 1) - E.OS_PRIOR[1] * var
        g[3] = (.5 * np.trace(Q) * nz + (E.NZ_PRIOR[0] - 1) - E.NZ_PRIOR[1] * nz) if math.exp(th[3]) > E.NZ_MIN else 0.
        g[4] = np.sum(al); return -(ll + lp), -g

    def _post(self):
        _, var, nz, c = self._unpack(self.theta); self.var, self.nz, self.c = var, nz, c; n = len(self.ys)
        self.L = np.linalg.cholesky(var * self._same + nz * np.eye(n)); self.alpha = cho_solve((self.L, True), self.ys - c)
        KgX = var * (np.arange(E.NG)[:, None] == self._at[None]).astype(float); W = np.linalg.solve(self.L, KgX.T); mu = c + KgX @ self.alpha; cov = var * np.eye(E.NG) - W.T @ W
        self.mu = self.ybar + self.ysd * mu; self.cov = self.ysd ** 2 * cov; self.sd = np.sqrt(np.maximum(np.diag(self.cov), 1e-18)); self.noise_var = self.ysd ** 2 * nz

    def __init__(self, X, y, theta0=None): self._at = where_on_grid(X); self._same = (self._at[:, None] == self._at[None]).astype(float); Base.__init__(self, X, y, theta0); self._std(None)


class C1:
    """e(d) given s2 ~ N(c, s2 / n0) independently, p(s2) proportional to 1 / s2, one s2, n0 = K0. Posterior: e(d) ~ t_N(mu_d, s2hat / k_d), k_d = n0 + n_d."""
    K0 = 1.

    def __init__(self, X, y, theta0=None):
        at = where_on_grid(X); y = np.asarray(y, float); n = np.bincount(at, minlength=E.NG).astype(float); s = np.bincount(at, y, minlength=E.NG); k = self.K0 + n; m0 = self.m0 = self._center(n, s)
        yb = np.where(n > 0, s / np.maximum(n, 1), 0.); ss = np.bincount(at, (y - yb[at]) ** 2, minlength=E.NG) + self.K0 * n * (yb - m0) ** 2 / k
        self.mu = (self.K0 * m0 + s) / k; self._var(ss, n); self.cov = np.diag(self.nv / k); self.sd = np.sqrt(self.nv / k); self.noise_var = float(self.nv.mean()); self.theta = None; self.refit = 0

    def _var(self, ss, n): N = n.sum(); self.nv = np.full(E.NG, ss.sum() / N); self.df = np.full(E.NG, N)


class D1(C1):
    """C1 with the prior mean c estimated: under the model the average of n outcomes at a combination has mean c and variance s2 (1 / n0 + 1 / n)."""
    def _center(self, n, s): w = self.K0 * n / (self.K0 + n); i = n > 0; return float((w[i] * s[i] / n[i]).sum() / w[i].sum())


class D0(D1):
    K0 = .01


MODEL = dict(A0=A0, AT=AT, B=B, D1=D1, D0=D0)


# ---------------------------------------------------------------- the acquisition function, Equation (2), with either look-ahead
def kg(mu, eff, tox, ex, adm, look=None):
    """KG_j = E max_x mu+(x) P+(x) - max_x mu(x) P(x), x over the treated live combinations and j (run_rev.product with t_lines); mu already has M subtracted."""
    top = float((mu * tox.pf)[ex].max()); out = np.zeros(E.NG)
    for j in np.flatnonzero(adm):
        e2 = ex.copy(); e2[j] = True; cols = np.flatnonzero(e2); pk, pf = tox.look(j, cols) if look is None else look[j]
        b = eff.cov[cols, j] / math.sqrt(eff.cov[j, j] + eff.nv[j] / C.R_K); m = mu[cols]
        out[j] = sum(pk[k] * t_lines(m * pf[k], b * pf[k], eff.df[j]) for k in range(C.R_K + 1)) - top
    return out


def scores(rule, eff, tox, tau, ex, adm):
    if rule != RULE: return _prev(rule, eff, tox, tau, ex, adm)
    mu = eff.mu - NB.NB_M[0]; return mu * tox.pf + (NB.O.left(tox) + 50.) * kg(mu, eff, tox, ex, adm)


C.scores = scores


LAST = {}; _final = C.final


def watch_final(mu, pf, tau, ex): LAST.update(pf=pf.copy(), tau=tau, ex=ex.copy()); return _final(mu, pf, tau, ex)


def one(n, arm, rep):
    """One trial. Beside the recommendation of the model itself, final_G is that of the Gaussian process on the same final data."""
    s, tau, td = RF.SET[n]; NB.NB_M[0] = FM.Mdef(s); LAST.clear(); M = MODEL[arm]

    class Watched(M):
        def __init__(self, X, y, theta0=None): M.__init__(self, X, y, theta0); LAST.update(X=X, y=y)
    C.Eff, C.final = Watched, watch_final
    try: r = V.run_trial(s, RULE, tau, rep, total=60, taud=td, elim=.95, **RF.VAR["fix85"])
    finally: C.Eff, C.final = Base, _final
    m = measures(n, arm, rep, r)
    if r["selected"].split()[-1] == "-1" and int(r["stopped"]) > 0: g = -1
    else: f = A0(LAST["X"], LAST["y"]); j, fb = _final(f.mu, LAST["pf"], tau, LAST["ex"]); g = -1 if fb else int(j)
    return dict(m, final_G=g, n_final=len(LAST["y"]))


def measures(n, arm, rep, r):
    from scipy.stats import norm
    s = RF.SET[n][0]; T = set(s.get("targets") or [s["target"]]); ok = norm.cdf(np.asarray(s["h"], float)) <= s["phi"] + 1e-9
    al = [int(x) for x in r["alloc"].split() if int(x) >= 0]; sel = int(r["selected"].split()[-1]); a = np.array(al)
    return dict(setting=n, arm=arm, replicate=rep, alloc=r["alloc"], selected=r["selected"], final=sel, correct=int(sel in T), toxic=int(sel >= 0 and not ok[sel]), none=int(sel < 0),
                treated=int(bool(T & set(al))), n_target=2 * int(sum(x in T for x in al)), above=2 * int((~ok[a]).sum()), combos=len(set(al)), events=r["events"], given_up=r["given_up"], stopped=r["stopped"])
