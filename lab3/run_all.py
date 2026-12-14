# -*- coding: utf-8 -*-
"""Прогін усіх завдань практикуму #3 (BB84) для заданого варіанта.

    python run_all.py --variant 2 [--seed 2026] [--out results]

Результати: results/variant_<k>/results.json, таблиці *.tex, рисунки *.png.
"""
import argparse, json, math, os, time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit.quantum_info import Statevector, partial_trace, DensityMatrix
from qiskit import QuantumCircuit

import bb84 as B

QBER_MAX = 0.11
L_KEY = 256


def save_circuits(out):
    specs = {
        "circ_noeve.png": dict(bit=1, a_basis=B.X, b_basis=B.X),
        "circ_ir.png": dict(bit=1, a_basis=B.X, b_basis=B.X, attack="ir", eve_basis=B.Z),
        "circ_cnot.png": dict(bit=1, a_basis=B.X, b_basis=B.X, attack="cnot"),
        "circ_noise.png": dict(bit=0, a_basis=B.Z, b_basis=B.Z, noise=True),
    }
    for fn, kw in specs.items():
        fig = B.round_circuit(**kw).draw("mpl", fold=-1, scale=0.8)
        fig.savefig(os.path.join(out, fn), dpi=200, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------- Завдання 1
def task1a(rng, N=2000, delta=0.25):
    s = B.run_session(N, rng).sift(delta, rng)
    return dict(N=N, sifted=len(s.sifted_idx), test=len(s.test_idx), key=len(s.key_idx),
                qber_test=s.qber_test(), qber_sifted=s.qber_sifted())


def task1b(v, rng, out):
    s = B.run_session(12, rng, bits=v["bits"], a_bases=v["a_bases"], b_bases=v["b_bases"]).sift(v["delta"], rng)
    rows = []
    for i in range(12):
        match = s.a_bases[i] == s.b_bases[i]
        rows.append(dict(i=i + 1, bit=int(s.bits[i]), a_basis=B.BASIS_NAME[int(s.a_bases[i])],
                         state=B.STATE_NAME[(int(s.bits[i]), int(s.a_bases[i]))],
                         b_basis=B.BASIS_NAME[int(s.b_bases[i])], bob=int(s.bob[i]),
                         match=bool(match), deterministic=bool(match),
                         role=("тест" if i in s.test_idx else "ключ") if match else "—"))
    sifted = "".join(str(int(s.bob[i])) for i in s.sifted_idx)
    key = "".join(str(int(s.bob[i])) for i in s.key_idx)
    # LaTeX-таблиця
    st = {"|0>": r"$|0\rangle$", "|1>": r"$|1\rangle$", "|+>": r"$|+\rangle$", "|->": r"$|-\rangle$"}
    bn = {"B+": r"$\mathcal{B}_+$", "Bx": r"$\mathcal{B}_\times$"}
    lines = [r"\begin{tabular}{c|cccc|c|c|c}", r"\hline",
             r"$i$ & $b_{A,i}$ & $\beta_{A,i}$ & стан & $\beta_{B,i}$ & результат Боба & збіг & просіяний ключ \\ \hline"]
    for r in rows:
        bob = str(r["bob"]) if r["match"] else f"{r['bob']}$^{{*}}$"
        lines.append(f"{r['i']} & {r['bit']} & {bn[r['a_basis']]} & {st[r['state']]} & {bn[r['b_basis']]} & {bob} & "
                     f"{'так' if r['match'] else 'ні'} & {(str(r['bob']) + ' (' + r['role'] + ')') if r['match'] else '—'} \\\\")
    lines += [r"\hline", r"\end{tabular}"]
    open(os.path.join(out, "table12.tex"), "w").write("\n".join(lines))
    return dict(rows=rows, sifted=sifted, sifted_positions=[int(i) + 1 for i in s.sifted_idx],
                test_positions=[int(i) + 1 for i in s.test_idx], key=key,
                qber_test=s.qber_test(), qber_sifted=s.qber_sifted())


def task1c(v, rng, out, sessions=1000):
    delta = v["delta"]
    N_min, K_min = B.min_N(L_KEY, delta)
    N_norm, _ = B.min_N_normal(L_KEY, delta)
    probe = sorted({N_min - 30, N_min - 15, N_min - 1, N_min, N_min + 15, N_min + 30})
    exp = {}
    t0 = time.time()
    for N in probe:
        ok, keys = 0, []
        for _ in range(sessions):
            s = B.run_session(N, rng).sift(delta, rng)
            keys.append(len(s.key_idx))
            ok += len(s.key_idx) >= L_KEY
        exp[N] = dict(p_exp=ok / sessions, p_theory=B.p_success(N, L_KEY, delta),
                      key_mean=float(np.mean(keys)), key_min=int(np.min(keys)))
    # точніша перевірка в самій точці N_min (10 000 сеансів)
    big = 10 * sessions
    ok_big = sum(len(B.run_session(N_min, rng).sift(delta, rng).key_idx) >= L_KEY for _ in range(big))
    exp_big = dict(N=N_min, sessions=big, p_exp=ok_big / big)
    # графік
    Ns = np.arange(N_min - 80, N_min + 60)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(Ns, [B.p_success(int(n), L_KEY, delta) for n in Ns], label="теорія (точний біноміальний)")
    ax.errorbar(probe, [exp[n]["p_exp"] for n in probe],
                yerr=[1.96 * math.sqrt(max(exp[n]["p_exp"] * (1 - exp[n]["p_exp"]), 1e-4) / sessions) for n in probe],
                fmt="o", ms=4, capsize=3, label=f"експеримент ({sessions} сеансів у точці)")
    ax.axhline(0.99, ls="--", c="r", lw=0.8, label="0.99")
    ax.axvline(N_min, ls=":", c="k", lw=0.8)
    ax.set_xlabel("N (передано кубітів)"); ax.set_ylabel(f"P(ключ ≥ {L_KEY} біт)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_N.png"), dpi=200); plt.close(fig)
    return dict(delta=delta, K_min=K_min, N_min=N_min, N_normal=N_norm,
                N_naive=math.ceil(2 * K_min), sessions=sessions, probe=exp, big=exp_big, seconds=round(time.time() - t0, 1))


# ---------------------------------------------------------------- Завдання 2
def summarize(sessions, rng):
    q = [s.qber_sifted() for s in sessions]
    qp = [s.qber_sifted(B.Z) for s in sessions]
    qx = [s.qber_sifted(B.X) for s in sessions]
    g, k = zip(*[s.eve_stats(rng) for s in sessions])
    gp = [s.eve_stats(rng, s.sifted_idx[s.a_bases[s.sifted_idx] == B.Z])[0] for s in sessions]
    gx = [s.eve_stats(rng, s.sifted_idx[s.a_bases[s.sifted_idx] == B.X])[0] for s in sessions]
    f = lambda a: dict(mean=float(np.mean(a)), std=float(np.std(a)))
    return dict(qber=f(q), qber_plus=f(qp), qber_x=f(qx), eve_guessed=f(g), eve_known=f(k),
                eve_guessed_plus=f(gp), eve_guessed_x=f(gx))


def task2a(rng, sessions=100, N=2000):
    S = [B.run_session(N, rng, attack="ir", p_eve=1.0).sift(0.25, rng) for _ in range(sessions)]
    return dict(sessions=sessions, N=N, **summarize(S, rng))


def task2b(rng, sessions=100, N=2000):
    S = [B.run_session(N, rng, attack="cnot", p_eve=1.0).sift(0.25, rng) for _ in range(sessions)]
    return dict(sessions=sessions, N=N, **summarize(S, rng))


def task2c():
    """Точний аналіз: стан (Аліса ⊗ |0>_E) після CNOT, редукована матриця Боба,
    спільні ймовірності (результат Боба в базисі Аліси, результат Єви в B+)."""
    out = {}
    for (bit, basis), name in B.STATE_NAME.items():
        qc = QuantumCircuit(2)              # q0 -- кубіт Аліси/Боба, q1 -- анцила Єви
        B.prepare(qc, 0, bit, basis)
        qc.cx(0, 1)
        sv = Statevector(qc)
        amps = {f"|{k[::-1]}>": complex(round(a.real, 6), round(a.imag, 6))
                for k, a in sv.to_dict().items()}             # запис |Аліса Єва>
        rho_b = partial_trace(DensityMatrix(sv), [1]).data
        m = QuantumCircuit(2)
        if basis == B.X:
            m.h(0)                         # Боб вимірює у базисі Аліси
        p = Statevector(qc.compose(m)).probabilities_dict()   # ключ 'e b'
        joint = {f"bob={k[1]},eve={k[0]}": round(v, 6) for k, v in sorted(p.items())}
        p_err = sum(v for k, v in p.items() if int(k[1]) != bit)
        p_eve_ok = sum(v for k, v in p.items() if int(k[0]) == bit)
        out[name] = dict(amplitudes={k: [v.real, v.imag] for k, v in amps.items()},
                         rho_bob=[[round(float(x.real), 6) for x in row] for row in rho_b],
                         joint=joint, p_bob_error=round(p_err, 6), p_eve_correct=round(p_eve_ok, 6))
    return out


# ---------------------------------------------------------------- Завдання 3
def task3a(v, rng, N_long=20000, reps=20, sessions_real=1000):
    q, p = v["q"], v["p_eve"]
    res = {}
    for attack in ("ir", "cnot"):
        S = [B.run_session(N_long, rng, attack=attack, p_eve=p, q_noise=q).sift(v["delta"], rng) for _ in range(reps)]
        res[attack] = dict(**summarize(S, rng), theory=B.qber_theory(p, q, attack))
    S0 = [B.run_session(N_long, rng, q_noise=q).sift(v["delta"], rng) for _ in range(reps)]
    res["noise_only"] = dict(**summarize(S0, rng), theory=B.qber_theory(0, q))
    # реалістичний сеанс із N_min кубітів: як часто контроль QBER_test > 11% перериває сеанс
    N_min, _ = B.min_N(L_KEY, v["delta"])
    det = {}
    for name, kw in (("noise_only", dict()), ("ir", dict(attack="ir", p_eve=p)), ("cnot", dict(attack="cnot", p_eve=p))):
        qt = []
        for _ in range(sessions_real):
            s = B.run_session(N_min, rng, q_noise=q, **kw).sift(v["delta"], rng)
            qt.append(s.qber_test())
        qt = np.array(qt)
        det[name] = dict(N=N_min, sessions=sessions_real, abort_rate=float(np.mean(qt > QBER_MAX)),
                         qber_test_mean=float(qt.mean()), qber_test_std=float(qt.std()))
    res["detection_at_Nmin"] = det
    return res


def task3b(v, rng, out, N=20000, reps=10):
    q = v["q"]
    ps = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    data = {"ir": [], "cnot": []}
    for attack in data:
        for p in ps:
            S = [B.run_session(N, rng, attack=attack if p > 0 else None, p_eve=p, q_noise=q).sift(v["delta"], rng)
                 for _ in range(reps)]
            sm = summarize(S, rng)
            data[attack].append(dict(p=p, **sm, theory=B.qber_theory(p, q, attack)))
    pth = B.p_eve_threshold(q, QBER_MAX, "ir")
    pth_c = B.p_eve_threshold(q, QBER_MAX, "cnot")
    pp = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    for attack, mk, lab, col in (("ir", "o", "перехоплення–надсилання", "C0"), ("cnot", "s", "CNOT", "C2")):
        d = data[attack]
        ax[0].errorbar(ps, [x["qber"]["mean"] for x in d], yerr=[x["qber"]["std"] for x in d], fmt=mk, ms=5,
                       capsize=3, color=col, mfc="none" if attack == "cnot" else col, label=f"{lab}: експеримент")
        ax[0].plot(pp, [B.qber_theory(x, q, attack) for x in pp], "-" if attack == "ir" else "--", lw=1, color=col,
                   label=f"{lab}: теорія")
        ax[1].errorbar(ps, [x["eve_guessed"]["mean"] for x in d], yerr=[x["eve_guessed"]["std"] for x in d],
                       fmt=mk, ms=6 if attack == "cnot" else 4, capsize=3, color=col, mfc="none" if attack == "cnot" else col,
                       label=f"{lab}: вгадано (експ.)")
    ax[0].axhline(QBER_MAX, c="r", ls=":", label="поріг QBER$_{max}$ = 11%")
    ax[0].axvline(pth, c="gray", ls=":", lw=0.8)
    ax[0].text(pth + 0.01, 0.02, f"$p^*$≈{pth:.2f}", fontsize=8)
    ax[0].set_xlabel("$p_{eve}$"); ax[0].set_ylabel("QBER"); ax[0].set_title(f"QBER($p_{{eve}}$), $q_{{noise}}$={q}")
    ax[1].plot(pp, [B.eve_guess_theory(x) for x in pp], "-", lw=1, color="gray", label="теорія: 0.5 + 0.25$p_{eve}$")
    ax[1].errorbar(ps, [x["eve_known"]["mean"] for x in data["ir"]], yerr=[x["eve_known"]["std"] for x in data["ir"]],
                   fmt="^", ms=5, capsize=3, color="C3", label="знає напевно (IR, експ.)")
    ax[1].plot(pp, pp / 2, ":", lw=1, color="C3", label="теорія: $p_{eve}/2$")
    ax[1].set_xlabel("$p_{eve}$"); ax[1].set_ylabel("частка бітів ключа"); ax[1].set_title("Інформація Єви")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_qber_peve.png"), dpi=200); plt.close(fig)
    return dict(q=q, p_values=ps, data=data, p_threshold_ir=pth, p_threshold_cnot=pth_c, N=N, reps=reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    np.random.seed(a.seed)                 # сіди Aer
    rng = np.random.default_rng(a.seed)    # класична випадковість протоколу
    v = B.variant(a.variant)
    out = os.path.join(a.out, f"variant_{a.variant}")
    os.makedirs(out, exist_ok=True)
    R = dict(variant=a.variant, params={k: v[k] for k in ("delta", "q", "p_eve")}, seed=a.seed)
    t = time.time()
    save_circuits(out)
    R["task1a"] = task1a(rng, delta=v["delta"]); print("1a", R["task1a"], flush=True)
    R["task1b"] = task1b(v, rng, out); print("1b", R["task1b"]["sifted"], R["task1b"]["key"], flush=True)
    R["task1c"] = task1c(v, rng, out); print("1c", {k: R["task1c"][k] for k in ("K_min", "N_min", "N_normal")}, flush=True)
    R["task2a"] = task2a(rng); print("2a", R["task2a"]["qber"], R["task2a"]["eve_known"], flush=True)
    R["task2b"] = task2b(rng); print("2b", R["task2b"]["qber_plus"], R["task2b"]["qber_x"], flush=True)
    R["task2c"] = task2c()
    R["task3a"] = task3a(v, rng); print("3a", {k: R["task3a"][k]["qber"] for k in ("ir", "cnot", "noise_only")}, flush=True)
    R["task3b"] = task3b(v, rng, out); print("3b done", flush=True)
    R["seconds"] = round(time.time() - t, 1)
    json.dump(R, open(os.path.join(out, "results.json"), "w"), ensure_ascii=False, indent=1, default=str)
    print("total s:", R["seconds"])


if __name__ == "__main__":
    main()
