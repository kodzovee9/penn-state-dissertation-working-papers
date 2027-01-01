"""
Who can afford to verify? Model verification, exhibits, and robustness.

Generates: Figures 1-4 (PNG), results.txt (every number quoted in the paper).
Checks Propositions 1-4 numerically; the script stops if any check fails.
Parameters are illustrative, not calibrated. Deterministic (fixed seeds).
Requires numpy, matplotlib. Runtime: under 1 minute.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = []


def say(s=""):
    print(s)
    OUT.append(s)


BASE = dict(b=1.0, q=0.8, c0=0.20, eta=1.0, L_med=1.5, L_sd=0.5,
            a_sd=0.5, A_med=0.20, A_sd=0.8, rho=0.4,
            gam=0.5, lam=0.2, e_sd=0.3)
ABSTAIN, BLIND, CHECK = 0, 1, 2


# ---------------------------------------------------------------- model
def payoffs(p, L, c, b, q):
    """Expected private returns to unchecked (U) and checked (V) use."""
    return p*b - (1-p)*L, p*b - (1-p)*(1-q)*L - c


def choose(p_belief, L, c, liquid, b, q):
    """Best feasible action given beliefs; checking is paid upfront."""
    U, V = payoffs(p_belief, L, c, b, q)
    V = np.where(c <= liquid, V, -np.inf)
    return np.where((V > U) & (V > 0), CHECK, np.where(U >= 0, BLIND, ABSTAIN))


def returns(act, p, L, c, b, q):
    U, V = payoffs(p, L, c, b, q)
    return np.where(act == CHECK, V, np.where(act == BLIND, U, 0.0))


def draw(N, seed, P):
    r = np.random.default_rng(seed)
    z1, z2, z3, z4 = r.standard_normal((4, N))
    a = np.exp(P['a_sd']*z1)
    A = P['A_med']*np.exp(P['A_sd']*(P['rho']*z1 + np.sqrt(1-P['rho']**2)*z2))
    L = P['L_med']*np.exp(P['L_sd']*z3)
    c = P['c0']*a**(-P['eta'])
    y0 = P['gam']*np.log(a) + P['lam']*np.log(A) + P['e_sd']*z4
    return a, A, L, c, y0


def decompose(act, tau, y0):
    D = act > 0
    att = tau[D].mean()
    sel = y0[D].mean() - y0[~D].mean()
    naive = (y0+tau)[D].mean() - y0[~D].mean()
    assert abs(naive - att - sel) < 1e-10
    return naive, att, sel


# ---------------------------------------------------------------- Props 1-2
def check_thresholds():
    r = np.random.default_rng(1)
    n = 200_000
    b, q = r.uniform(.2, 3, n), r.uniform(.05, .99, n)
    L, c, p = r.uniform(.1, 5, n), r.uniform(.001, 2, n), r.uniform(0, 1, n)
    pV, pU = ((1-q)*L + c)/(b+(1-q)*L), L/(b+L)
    pS, cbar = 1 - c/(q*L), q*L*b/(b+L)
    ok = c < cbar
    assert np.all((pV < pU)[ok] & (pU < pS)[ok])
    pred = np.where(ok, np.where(p < pV, 0, np.where(p < pS, 2, 1)),
                    np.where(p < pU, 0, 1))
    assert np.array_equal(pred, choose(p, L, c, np.inf, b, q))
    # Prop 2: loss from being unable to check is a tent peaking at pU, height cbar - c
    U, V = payoffs(p, L, c, b, q)
    loss = np.maximum(np.maximum(U, V), 0) - np.maximum(U, 0)
    tent = np.where(~ok | (p < pV) | (p >= pS), 0, np.where(p < pU, V, (1-p)*q*L - c))
    assert np.allclose(loss, tent)
    U, V = payoffs(pU, L, c, b, q)
    assert np.allclose(np.maximum(V, 0), np.maximum(cbar-c, 0)) and np.allclose(U, 0)
    say(f"Props 1-2: 0 mismatches in {n:,} random parameter draws")


def fig_representative():
    b, q, L, c, xi = 1.0, .8, 1.5, .2, 1.0
    pV, pU = ((1-q)*L+c)/(b+(1-q)*L), L/(b+L)
    pS, cbar = 1-c/(q*L), q*L*b/(b+L)
    say(f"Representative user: pV={pV:.3f} pU={pU:.3f} p*={pS:.3f} "
        f"cbar={cbar:.3f} peak loss={cbar-c:.3f}")
    say(f"  error rate at p*: {(1-pS)*(1-q):.3f} -> {1-pS:.3f}; "
        f"social surplus falls by xi*q*(1-p*)={xi*q*(1-pS):.3f} (xi={xi})")
    p = np.linspace(.2, .999, 4000)
    act = choose(p, L, c, np.inf, b, q)
    err = np.where(act == CHECK, (1-p)*(1-q), np.where(act == BLIND, 1-p, np.nan))
    priv = returns(act, p, L, c, b, q)
    assert np.all(np.diff(priv) >= -1e-12)
    soc = priv - xi*np.nan_to_num(err)
    f, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for lab, k, s in (("checked use", CHECK, "-"), ("unchecked use", BLIND, "-")):
        ax[0].plot(p[act == k], err[act == k], s, label=lab, lw=2)
    ax[0].set(title="(a) Undetected error rate", xlabel="AI reliability p", ylabel="Probability")
    ax[1].plot(p, priv, lw=2, label="private surplus")
    ax[1].plot(p, np.where(np.abs(np.gradient(soc)) > .02, np.nan, soc), lw=2,
               label="social surplus (ξ = 1)")
    ax[1].set(title="(b) Expected surplus", xlabel="AI reliability p")
    for x in ax:
        x.axvline(pS, color=".5", ls=":", lw=1)
        x.legend(frameon=False)
    save(f, "regimes.png")

    con = np.maximum(payoffs(p, L, c, b, q)[0], 0)
    f, x = plt.subplots(figsize=(5.6, 3.6))
    x.plot(p, priv-con, lw=2)
    for v, t in ((pV, "$p_V$"), (pU, "$p_U$"), (pS, "$p^*$")):
        x.axvline(v, color=".5", ls=":", lw=1)
        x.text(v+.008, (cbar-c)*1.04, t)
    x.set(xlabel="AI reliability p", ylabel="Loss from being unable to check",
          ylim=(0, (cbar-c)*1.15))
    save(f, "constraint_cost.png")


def save(f, name):
    for x in f.axes:
        x.spines[['top', 'right']].set_visible(False)
    f.tight_layout()
    f.savefig(name, dpi=200)
    plt.close(f)


# ---------------------------------------------------------------- Prop 3
def credit(P, p, dbars, N=200_000, seed=7):
    a, A, L, c, y0 = draw(N, seed, P)
    rows = []
    prev = None
    for d in dbars:
        act = choose(p, L, c, A+d, P['b'], P['q'])
        tau = returns(act, p, L, c, P['b'], P['q'])
        if prev is not None:
            act0, tau0 = prev
            assert np.all(tau >= tau0 - 1e-12)          # welfare never falls
            assert not np.any((act == 0) & (act0 > 0))  # adoption never falls
            # exact finite-change version of Prop 3
            E, S = (act > 0) & (act0 == 0), (act0 > 0)
            n1, n0, e = S.sum(), (act0 == 0).sum(), E.sum()
            Y1, Y0 = (y0+tau0)[S].mean(), y0[act0 == 0].mean()
            g = (tau-tau0)[S].sum()
            m, t = (y0[E].mean(), tau[E].mean()) if e else (0., 0.)
            d1 = (e*(m+t-Y1)+g)/(n1+e) + e*(m-Y0)/(n0-e)
            assert abs(d1 - (decompose(act, tau, y0)[0]
                             - decompose(act0, tau0, y0)[0])) < 1e-9
        prev = act, tau
        rows.append((d, *decompose(act, tau, y0), (act > 0).mean(),
                     (act == CHECK).mean(), tau.mean()))
    return np.array(rows)


def fig_credit():
    d = np.linspace(0, .6, 25)
    f, ax = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True)
    for x, p in zip(ax, (.5, .6, .75)):
        r = credit(BASE, p, d)
        for j, l, s in ((1, "naive gap", "-"), (2, "causal effect on adopters", "--"),
                        (3, "selection", "-."), (6, "mean surplus, population", ":")):
            x.plot(d, r[:, j], s, lw=2, label=l)
        x.axhline(0, color=".7", lw=.8)
        x.set(title=f"p = {p}", xlabel="Borrowing limit")
        for i, t in ((0, "no credit"), (-1, "credit 0.6")):
            say(f"  p={p} {t}: naive={r[i,1]:+.3f} ATT={r[i,2]:+.3f} selection={r[i,3]:+.3f} "
                f"adopt={r[i,4]:.1%} check={r[i,5]:.1%} mean surplus={r[i,6]:+.3f}")
    ax[0].legend(frameon=False, fontsize=8)
    save(f, "credit_drift.png")


def robustness(draws=2000):
    r = np.random.default_rng(11)
    down = n = 0
    for i in range(draws):
        P = dict(BASE, q=r.uniform(.5, .95), c0=r.uniform(.05, .4), eta=r.uniform(0, 2),
                 L_med=r.uniform(.5, 3), A_med=r.uniform(.05, .5), rho=r.uniform(0, .8),
                 gam=r.uniform(0, 1), lam=r.uniform(0, .5))
        p = r.uniform(.3, .9)
        a, A, L, c, y0 = draw(5000, 1000+i, P)
        acts = [choose(p, L, c, A+d, P['b'], P['q']) for d in (0, .6)]
        if any(min((x > 0).mean(), (x == 0).mean()) < .02 for x in acts):
            continue
        ts = [returns(x, p, L, c, P['b'], P['q']) for x in acts]
        assert ts[1].mean() >= ts[0].mean() - 1e-12
        n += 1
        down += decompose(acts[1], ts[1], y0)[0] < decompose(acts[0], ts[0], y0)[0]
    say(f"Robustness: credit raises mean surplus in all {n} usable random economies "
        f"(of {draws}); naive gap falls in {down/n:.1%}")


# ---------------------------------------------------------------- Prop 4
def experiment():
    P, p, omega = BASE, .5, .25
    a, A, L, c, y0 = draw(200_000, 7, P)
    b, q = P['b'], P['q']
    Q = np.digitize(a, np.quantile(a, [.2, .4, .6, .8]))
    ph = p + omega
    arms = {
        "AI access only": (ph, c, A),
        "AI + credit 0.6": (ph, c, A+.6),
        "AI + accurate beliefs": (p, c, A),
        "AI + free checking": (ph, 0*c, A),
        "AI + beliefs + credit": (p, c, A+.6),
    }
    say(f"Experiment: true p={p}, believed p={ph}; effects by ability quintile (low to high)")
    say("  'net' charges the program for the checking cost it pays")
    f, x = plt.subplots(figsize=(6.6, 3.8))
    for name, (pb, cc, liq) in arms.items():
        act = choose(pb, L, cc, liq, b, q)
        t = returns(act, p, L, cc, b, q)
        net = t - np.where(act == CHECK, c-cc, 0)
        by = [t[Q == k].mean() for k in range(5)]
        say(f"  {name:24s} mean={t.mean():+.3f} net={net.mean():+.3f} blind={(act==BLIND).mean():.1%} "
            f"check={(act==CHECK).mean():.1%} | " + " ".join(f"{v:+.3f}" for v in by))
        if pb == p:
            assert t.min() >= 0          # accurate beliefs: no expected losses
        x.plot(range(1, 6), by, "o-", lw=2, ms=4, label=name)
    x.axhline(0, color=".6", lw=.8)
    x.set(xlabel="Ability quintile", ylabel="Expected effect of AI access", xticks=range(1, 6))
    x.legend(frameon=False, fontsize=8)
    save(f, "experiment.png")


if __name__ == "__main__":
    check_thresholds()
    fig_representative()
    say("Credit experiment")
    fig_credit()
    robustness()
    experiment()
    open("results.txt", "w").write("\n".join(OUT)+"\n")
