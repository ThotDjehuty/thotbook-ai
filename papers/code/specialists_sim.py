"""Many small specialists or one monolith, under a resident-memory budget.

Section "Specialists versus a Monolith" of the paper. Three parts:

1. Static, information-theoretic: with per-task error laws
   eps_k(s) = c_k + a_k s^(-alpha) (s = resident GB of weights), a monolith of
   size M shares its capacity across K tasks (transfer coefficient rho), while
   a specialist per task can use the whole budget M because only the one in
   use must be resident. Theorem 1 gives the gap in closed form at rho = 0 via
   the Renyi entropy of order 1/(1+alpha) of the cost-weighted task mixture;
   here it is checked numerically and extended to rho > 0 by convex
   minimisation over the monolith's allocation.

2. Dynamic, stochastic control: swapping specialists costs L time slots. An
   average-cost MDP (state: resident model, remaining load slots, queue per
   task type) is solved exactly by relative value iteration and compared with
   the monolith (exact Markov chain) and four heuristic policies.

3. Monte Carlo of every policy, with 95% CIs from a block bootstrap of the
   per-slot cost series (non-overlapping blocks, l = 21, B = 2000).

Calibration (Remark in the paper): M = 3.21 GB is the router budget measured
on 2026-12-09; specialist load times come from the measured cold start of the
embedding specialist and the logged starts of 2.7-4.1 GB models; the error
exponents bracket published scaling laws (alpha in [0.076, 0.3]).

    python specialists_sim.py > specialists.json      (kernel rhftlab)
"""
import json
import math
import sys

import numpy as np
from scipy.optimize import minimize

RNG = np.random.default_rng(2026)

# ---------------------------------------------------------------- calibration
M = 3.21                         # GB, router budget measured 2026-12-09
K = 3                            # task types: topic labels, equations, synthesis
PI = np.array([0.5, 0.3, 0.2])   # task mixture
A = np.array([0.35, 0.55, 0.45]) # error scale per task at 1 GB
C0 = np.array([0.02, 0.03, 0.02])
EPS_BAR = 0.9                    # error when the wrong specialist answers
P_ARR = 0.7                      # arrival probability per slot (70% load)
H_COST = 1.0                     # holding cost per waiting task per slot
C_ERR = 20.0                     # cost of one wrong answer, in slots of waiting
Q_MAX = 6                        # queue truncation per type
DROP = 50.0                      # cost of a task refused by a full queue


def eps(k, s, alpha):
    return C0[k] + A[k] * s ** (-alpha)


def renyi(p, beta):
    p = p[p > 0]
    if abs(beta - 1) < 1e-12:
        return float(-(p * np.log(p)).sum())
    return float(np.log((p ** beta).sum()) / (1 - beta))


def monolith_alloc(alpha, rho):
    """min_w sum_k pi_k eps_k(M (rho + (1-rho) w_k)) over the simplex."""
    def f(z):
        w = np.exp(z) / np.exp(z).sum()
        return float((PI * np.array([eps(k, M * (rho + (1 - rho) * w[k]), alpha) for k in range(K)])).sum())
    best = min((minimize(f, z0, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14, "maxiter": 20000})
                for z0 in [np.zeros(K), np.log(PI), np.log(PI * A)]), key=lambda r: r.fun)
    w = np.exp(best.x) / np.exp(best.x).sum()
    return w, np.array([eps(k, M * (rho + (1 - rho) * w[k]), alpha) for k in range(K)])


def theory(alpha):
    """Theorem 1 at rho = 0: closed form against the numerical optimum."""
    beta = 1 / (1 + alpha)
    Abar = float((PI * A).sum())
    q = PI * A / Abar
    closed = Abar * M ** (-alpha) * (math.exp(alpha * renyi(q, beta)) - 1)
    w, e = monolith_alloc(alpha, 0.0)
    numeric = float((PI * e).sum() - (PI * np.array([eps(k, M, alpha) for k in range(K)])).sum())
    w_closed = (PI * A) ** beta / ((PI * A) ** beta).sum()
    # the gap depends on the mixture only through H_beta(q): plot it as a
    # function of that entropy, up to a uniform mixture over 8 task types
    curve = [[h, Abar * M ** (-alpha) * (math.exp(alpha * h) - 1)] for h in np.linspace(0, math.log(8), 31)]
    return {"alpha": alpha, "beta": beta, "H_beta_q": renyi(q, beta), "gap_closed": closed,
            "gap_numeric": numeric, "w_closed": w_closed.tolist(), "w_numeric": w.tolist(), "curve": curve}


# ------------------------------------------------------------------ the MDP
def build(L):
    """States (r, l, q_0..q_{K-1}); returns index helpers."""
    Q1 = Q_MAX + 1
    shape = (K, L + 1) + (Q1,) * K
    return shape, int(np.prod(shape))


def solve_mdp(L, e_spec, iters=20000, tol=1e-9):
    """Relative value iteration, average cost. Actions with l = 0: serve the
    resident type, switch to j (start loading), or idle when nothing waits."""
    shape, n = build(L)
    idx = np.arange(n).reshape(shape)
    states = np.array(np.unravel_index(np.arange(n), shape)).T      # (n, 2+K)
    r, l, q = states[:, 0], states[:, 1], states[:, 2:]
    nA = 1 + K                                                      # 0 = serve/idle, 1+j = switch to j
    cost = np.full((n, nA), np.inf)
    nxt = np.zeros((n, nA, K + 1), dtype=np.int64)                  # successor per arrival outcome
    prob = np.concatenate([[1 - P_ARR], P_ARR * PI])

    def successors(r2, l2, q2, extra_cost):
        out = np.zeros((len(r2), K + 1), dtype=np.int64)
        c = extra_cost + H_COST * q2.sum(1)
        for a in range(K + 1):
            qa = q2.copy()
            if a > 0:
                k = a - 1
                full = qa[:, k] >= Q_MAX
                qa[~full, k] += 1
                c = c + prob[a] * DROP * full
            out[:, a] = idx[(r2, l2) + tuple(qa.T)]
        return out, c

    # action 0: serve (or wait out the load, or idle)
    loading = l > 0
    serve = (~loading) & (q[np.arange(n), r] > 0)
    q0 = q.copy()
    q0[serve, r[serve]] -= 1
    l0 = np.where(loading, l - 1, 0)
    ec = np.where(serve, C_ERR * e_spec[r], 0.0)
    nxt[:, 0], cost[:, 0] = successors(r, l0, q0, ec)
    # actions 1+j: switch (only when not loading and j != r)
    for j in range(K):
        ok = (~loading) & (r != j)
        rr = np.where(ok, j, r)
        ll = np.where(ok, L, l)
        if L == 0:   # instantaneous: switch and serve in the same slot
            s2 = ok & (q[np.arange(n), j] > 0)
            qj = q.copy()
            qj[s2, j] -= 1
            nn, cc = successors(rr, np.zeros(n, dtype=np.int64), qj, np.where(s2, C_ERR * e_spec[j], 0.0))
        else:
            nn, cc = successors(rr, np.maximum(ll - 1, 0), q, 0.0)
        cost[ok, 1 + j] = cc[ok]
        nxt[ok, 1 + j] = nn[ok]
    h = np.zeros(n)
    for it in range(iters):
        qv = cost + (h[nxt] * prob).sum(-1)
        hn = qv.min(1)
        g = hn[0]
        hn = hn - g
        if np.max(np.abs(hn - h)) < tol:
            h = hn
            break
        h = hn
    policy = qv.argmin(1)
    return float(g), policy, idx, shape


def monolith_exact(e_mono):
    """The monolith never switches: a single queue (total count), FIFO."""
    QT = Q_MAX * K
    P = np.zeros((QT + 1, QT + 1))
    c = np.zeros(QT + 1)
    em = float((PI * e_mono).sum())
    for n in range(QT + 1):
        m = n - 1 if n > 0 else 0
        c[n] = (C_ERR * em if n > 0 else 0) + H_COST * m
        P[n, m] += 1 - P_ARR
        if m + 1 <= QT:
            P[n, m + 1] += P_ARR
        else:
            P[n, m] += P_ARR
            c[n] += P_ARR * DROP
    w, v = np.linalg.eig(P.T)
    st = np.real(v[:, np.argmin(np.abs(w - 1))])
    st = st / st.sum()
    return float(st @ c)


# ------------------------------------------------------------- Monte Carlo
def simulate(policy_name, L, e_spec, e_mono, T=200_000, delta=0.0, mdp=None, theta=2):
    q = np.zeros(K, dtype=int)
    r, l = 0, 0
    costs = np.empty(T)
    errs = served = switches = 0
    fifo = []                                     # arrival order of types
    arr = RNG.random(T) < P_ARR
    types = RNG.choice(K, size=T, p=PI)
    wrong = RNG.random(T)
    for t in range(T):
        c = 0.0
        if policy_name == "monolith":
            if fifo:
                k = fifo.pop(0)
                q[k] -= 1
                c += C_ERR * e_mono[k]
                errs += e_mono[k]
                served += 1
        elif l > 0:
            l -= 1
        else:
            if policy_name == "optimal":
                a = int(mdp[0][mdp[1][(r, l) + tuple(q)]])
                target = r if a == 0 else a - 1
            elif policy_name in ("fifo", "router"):
                target = fifo[0] if fifo else r
            elif policy_name == "exhaustive":
                target = r if q[r] > 0 else (int(np.argmax(q)) if q.sum() else r)
            elif policy_name == "threshold":
                j = int(np.argmax(q))
                target = j if (q[j] >= q[r] + theta or q[r] == 0) and q[j] > 0 else r
            if target != r:
                r, l = target, L
                switches += 1
            if l == 0 and q[r] > 0:
                q[r] -= 1
                if policy_name in ("fifo", "router"):
                    fifo.remove(r) if r in fifo else None
                else:
                    fifo.remove(r)
                e = e_spec[r]
                if policy_name == "router" and wrong[t] < delta:
                    e = EPS_BAR
                c += C_ERR * e
                errs += e
                served += 1
            elif l > 0:
                l -= 1
        c += H_COST * q.sum()              # waiting after service, before arrival (as in the MDP)
        if arr[t]:
            k = int(types[t])
            if q[k] < Q_MAX:
                q[k] += 1
                fifo.append(k)
            else:
                c += DROP
        costs[t] = c
    return costs, errs / max(served, 1), switches / max(served, 1)


# ------------------------------------------- co-resident small specialists
LAM = 0.7          # arrivals per monolith service time (monolith utilisation 0.7)


def cobham(lam_k, s_k, order):
    """Mean waiting time per class, non-preemptive priority M/G/1 with
    deterministic service s_k (Cobham 1954); `order` lists classes from the
    highest priority down."""
    w0 = float((lam_k * s_k ** 2).sum()) / 2
    wait = np.zeros(len(s_k))
    sigma = 0.0
    for k in order:
        prev = sigma
        sigma += lam_k[k] * s_k[k]
        wait[k] = w0 / ((1 - prev) * (1 - sigma))
    return wait


def coresident_cost(sizes, kappa, alpha, rho, policy):
    """Expected cost per task = holding x mean sojourn + error cost x error.
    Service time is proportional to resident bytes read per token (memory-
    bound CPU decoding): the monolith takes 1, specialist k takes s_k / M."""
    lam_k = LAM * PI
    if sizes is None:                       # monolith
        _, em = monolith_alloc(alpha, rho)
        s_k = np.ones(K)
        err = em
        order = list(range(K))
        wait = cobham(np.array([LAM]), np.array([1.0]), [0])[0] * np.ones(K)
    else:
        s_k = sizes / M
        err = np.array([C0[k] + kappa * A[k] * sizes[k] ** (-alpha) for k in range(K)])
        if policy == "fifo":
            w0 = float((lam_k * s_k ** 2).sum()) / 2
            wait = w0 / (1 - float((lam_k * s_k).sum())) * np.ones(K)
        else:                               # c-mu rule: shortest service first
            order = list(np.argsort(s_k))
            wait = cobham(lam_k, s_k, order)
    sojourn = wait + s_k
    return float(PI @ (H_COST * sojourn + C_ERR * err)), float(PI @ sojourn), float(PI @ err)


def best_sizes(kappa, alpha):
    """Static control: split the budget M among co-resident specialists to
    minimise the expected cost under the c-mu rule."""
    def f(z):
        w = np.exp(z) / np.exp(z).sum()
        return coresident_cost(M * w, kappa, alpha, 0.0, "cmu")[0]
    r = min((minimize(f, z0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 20000})
             for z0 in [np.zeros(K), np.log(PI), np.log(PI * A)]), key=lambda x: x.fun)
    return M * np.exp(r.x) / np.exp(r.x).sum()


def des(policy, s_k, err_k, n=400_000):
    """Discrete-event check of the formulas: Poisson arrivals, non-preemptive
    single server, per-task cost = holding x sojourn + error cost x error."""
    lam = LAM
    t_arr = np.cumsum(RNG.exponential(1 / lam, n))
    typ = RNG.choice(K, size=n, p=PI)
    queue = [[] for _ in range(K)]
    fifo = []
    out = np.empty(n)
    t = 0.0
    i = done = 0
    prio = list(np.argsort(s_k)) if policy == "cmu" else None
    while done < n:
        if not any(queue):
            t = max(t, t_arr[i])
        while i < n and t_arr[i] <= t:
            queue[typ[i]].append(i)
            fifo.append(i)
            i += 1
        if policy == "cmu":
            k = next(k for k in prio if queue[k])
            j = queue[k].pop(0)
            fifo.remove(j)
        else:
            j = fifo.pop(0)
            k = typ[j]
            queue[k].remove(j)
        t += s_k[k]
        out[j] = H_COST * (t - t_arr[j]) + C_ERR * err_k[k]
        done += 1
    return out


def block_ci(x, ell=21, B=2000):
    nb = len(x) // ell
    bm = x[: nb * ell].reshape(nb, ell).mean(1)
    rng = np.random.default_rng(7)
    boots = bm[rng.integers(0, nb, size=(B, nb))].mean(1)
    return float(bm.mean()), [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def main():
    out = {"calibration": {"M_GB": M, "K": K, "pi": PI.tolist(), "a": A.tolist(), "c": C0.tolist(),
                           "p_arrival": P_ARR, "holding": H_COST, "error_cost": C_ERR, "q_max": Q_MAX}}
    out["theory"] = [theory(a) for a in (0.076, 0.15, 0.3)]

    alpha, rho = 0.3, 0.5
    e_spec = np.array([eps(k, M, alpha) for k in range(K)])
    _, e_mono = monolith_alloc(alpha, rho)
    out["errors"] = {"alpha": alpha, "rho": rho, "specialist": e_spec.tolist(), "monolith": e_mono.tolist(),
                     "mean_specialist": float(PI @ e_spec), "mean_monolith": float(PI @ e_mono)}

    # exact phase diagram: optimal specialists minus monolith, per slot
    phase = []
    g_by_L = {L: solve_mdp(L, e_spec)[0] for L in (0, 1, 2, 4, 6, 8)}
    for rho_ in (0.0, 0.25, 0.5, 0.75, 0.9, 0.97):
        _, em = monolith_alloc(alpha, rho_)
        g_mono = monolith_exact(em)
        for L in (0, 1, 2, 4, 6, 8):
            g_opt = g_by_L[L]
            phase.append({"rho": rho_, "L": L, "g_optimal": g_opt, "g_monolith": g_mono, "diff": g_opt - g_mono})
            sys.stderr.write(f"rho={rho_} L={L} opt={g_opt:.3f} mono={g_mono:.3f}\n")
    out["phase"] = phase

    # Monte Carlo of every policy at rho = 0.5, with block-bootstrap CIs
    mc = []
    for L in (0, 1, 2, 4, 8):
        g_opt, pol, idx, shape = solve_mdp(L, e_spec)
        for name in ("monolith", "fifo", "router", "exhaustive", "threshold", "optimal"):
            costs, er, sw = simulate(name, L, e_spec, e_mono, delta=0.05, mdp=(pol, idx))
            mean, ci = block_ci(costs)
            mc.append({"L": L, "policy": name, "cost_per_slot": mean, "ci95": ci, "error_rate": er,
                       "switches_per_task": sw})
            sys.stderr.write(f"L={L} {name:10s} {mean:7.3f} [{ci[0]:.3f},{ci[1]:.3f}] err={er:.3f} sw={sw:.2f}\n")
        mc.append({"L": L, "policy": "optimal_exact", "cost_per_slot": g_opt})
    out["monte_carlo"] = mc

    # co-resident small specialists: exact costs over (rho, kappa), then DES
    co = []
    for kappa in (1.0, 0.8, 0.6):
        sz = best_sizes(kappa, alpha)
        for rho_ in (0.0, 0.25, 0.5, 0.75, 0.9, 0.97):
            mono = coresident_cost(None, kappa, alpha, rho_, "fifo")
            spf = coresident_cost(sz, kappa, alpha, rho_, "fifo")
            spc = coresident_cost(sz, kappa, alpha, rho_, "cmu")
            co.append({"kappa": kappa, "rho": rho_, "sizes_GB": sz.tolist(),
                       "monolith": mono, "specialists_fifo": spf, "specialists_cmu": spc})
            sys.stderr.write(f"kappa={kappa} rho={rho_} mono={mono[0]:.3f} fifo={spf[0]:.3f} cmu={spc[0]:.3f} sizes={np.round(sz,2)}\n")
    out["coresident"] = co

    kappa, rho_ = 1.0, 0.5
    sz = best_sizes(kappa, alpha)
    _, em = monolith_alloc(alpha, rho_)
    es = np.array([C0[k] + kappa * A[k] * sz[k] ** (-alpha) for k in range(K)])
    checks = []
    for name, s_k, e_k, pol in (("monolith", np.ones(K), em, "fifo"),
                                ("specialists_fifo", sz / M, es, "fifo"),
                                ("specialists_cmu", sz / M, es, "cmu")):
        x = des(pol, s_k, e_k)
        mean, ci = block_ci(x)
        exact = coresident_cost(None if name == "monolith" else sz, kappa, alpha, rho_, "cmu" if pol == "cmu" else "fifo")[0]
        checks.append({"policy": name, "des_mean": mean, "ci95": ci, "exact": exact})
        sys.stderr.write(f"DES {name:17s} {mean:.3f} [{ci[0]:.3f},{ci[1]:.3f}] exact {exact:.3f}\n")
    out["coresident_des"] = {"kappa": kappa, "rho": rho_, "sizes_GB": sz.tolist(), "rows": checks}
    json.dump(out, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
