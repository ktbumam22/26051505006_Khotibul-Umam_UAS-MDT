"""UAS Matematika Diskrit Terapan - Soal 4: DP (Bellman) dan simulasi Monte Carlo."""
import numpy as np

W = ["Cerah", "Berawan", "Hujan"]
P = np.array([[0.7, 0.2, 0.1],
              [0.3, 0.4, 0.3],
              [0.2, 0.3, 0.5]])
PV = [400, 250, 100]                 # kWh per hari
D, CAP, STEP = 350, 200, 50          # kebutuhan, kapasitas baterai, kelipatan
C_DAY, C_NIGHT = 1600, 1000          # Rp/kWh
T = 30
LEVELS = list(range(0, CAP + 1, STEP))


def step(s, u, w_next):
    """Isi baterai besok dan biaya satu hari."""
    net = s + u + PV[w_next] - D
    s_next = min(CAP, max(0, net))
    cost = C_NIGHT * u + C_DAY * max(0, -net)
    waste = max(0, net - CAP)
    return s_next, cost, waste


def solve_dp(T=T):
    V = {(s, w): 0.0 for s in LEVELS for w in range(3)}
    policy = [None] * T
    for t in reversed(range(T)):
        V_new, pol = {}, {}
        for s in LEVELS:
            for w in range(3):
                best = None
                for u in range(0, CAP - s + 1, STEP):
                    q = 0.0
                    for j in range(3):
                        s2, c, _ = step(s, u, j)
                        q += P[w, j] * (c + V[(s2, j)])
                    if best is None or q < best[0] - 1e-9:
                        best = (q, u)
                V_new[(s, w)], pol[(s, w)] = best
        V, policy[t] = V_new, pol
    return V, policy


def evaluate(rule, T=T):
    """Ekspektasi biaya eksak suatu aturan tetap."""
    V = {(s, w): 0.0 for s in LEVELS for w in range(3)}
    for _ in range(T):
        new = {}
        for s in LEVELS:
            for w in range(3):
                u = rule(s, w)
                new[(s, w)] = sum(P[w, j] * (step(s, u, j)[1] + V[(step(s, u, j)[0], j)])
                                  for j in range(3))
        V = new
    return V


def staff_rule(s, w):
    return CAP - s if w == 2 else 0


def stationary():
    A = np.vstack([P.T - np.eye(3), np.ones(3)])
    return np.linalg.lstsq(A, np.array([0, 0, 0, 1.0]), rcond=None)[0]


def weather_paths(n, T, rng):
    paths = np.zeros((n, T + 1), dtype=int)
    paths[:, 0] = rng.choice(3, size=n, p=stationary() / stationary().sum())
    cdf = P.cumsum(axis=1)
    for t in range(T):
        r = rng.random(n)
        paths[:, t + 1] = (r[:, None] > cdf[paths[:, t]]).sum(axis=1).clip(0, 2)
    return paths


def simulate(paths, choose):
    n = len(paths)
    cost, day_kwh, waste = np.zeros(n), np.zeros(n), np.zeros(n)
    for i, path in enumerate(paths):
        s = 0
        for t in range(T):
            u = choose(t, s, path[t])
            s2, c, x = step(s, u, path[t + 1])
            cost[i] += c
            day_kwh[i] += (c - C_NIGHT * u) / C_DAY
            waste[i] += x
            s = s2
    return cost, day_kwh, waste


def summary(x):
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), half


if __name__ == "__main__":
    pi = stationary()
    print("stasioner", pi, "PV rata-rata", pi @ PV)
    print("P^2", P @ P)

    V, policy = solve_dp()
    for t in (0, 14, 27, 28, 29):
        print("hari", t + 1, {W[w]: [policy[t][(s, w)] for s in LEVELS] for w in range(3)})
    Vs = evaluate(staff_rule)
    for w in range(3):
        print(W[w], "DP", round(V[(0, w)]), "staf", round(Vs[(0, w)]))
    print("eksak rata2 DP", sum(pi[w] * V[(0, w)] for w in range(3)),
          "staf", sum(pi[w] * Vs[(0, w)] for w in range(3)))

    # satu hari, s = 0
    for w in (1, 2):
        print(W[w], [(u, round(sum(P[w, j] * step(0, u, j)[1] for j in range(3)))) for u in LEVELS])

    rng = np.random.default_rng(2026)
    N = 10_000
    paths = weather_paths(N, T, rng)          # cuaca sama untuk kedua aturan
    res = {"DP": simulate(paths, lambda t, s, w: policy[t][(s, w)]),
           "Staf": simulate(paths, lambda t, s, w: staff_rule(s, w))}
    for name, (c, d, x) in res.items():
        print(name, "biaya", summary(c), "p95", np.percentile(c, 95),
              "kWh siang", summary(d), "PV terbuang", summary(x))
    diff = res["Staf"][0] - res["DP"][0]
    print("selisih", summary(diff), "std", diff.std(ddof=1),
          "frac DP lebih murah", (diff > 0).mean(), "frac sama", (diff == 0).mean())
