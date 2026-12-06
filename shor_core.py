import time
from collections import Counter
from fractions import Fraction
from math import gcd, ceil, log2, pi
from functools import reduce

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import UnitaryGate, QFTGate
from qiskit_aer import AerSimulator


def modular_multiplication(a, N):
    assert gcd(a, N) == 1
    n = ceil(log2(N)); dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        y = (a * x) % N if x < N else x
        U[y, x] = 1
    return UnitaryGate(U, label=f"U({a})")


def ctrl_modmul(a, N):
    assert gcd(a, N) == 1
    n = ceil(log2(N)); dim = 2 ** n
    U = np.zeros((2 * dim, 2 * dim), dtype=complex)
    for x in range(dim):
        U[2 * x, 2 * x] = 1                       # c=0: x -> x
        y = (a * x) % N if x < N else x
        U[2 * y + 1, 2 * x + 1] = 1               # c=1: x -> a*x mod N
    return UnitaryGate(U, label=f"cU({a})")


def ctrl_modmul_15(a, N=15):
    assert N == 15 and a in (1, 2, 4, 7, 8, 11, 13, 14)
    U = QuantumCircuit(4)
    if a in (2, 13): U.swap(2, 3); U.swap(1, 2); U.swap(0, 1)
    if a in (7, 8): U.swap(0, 1); U.swap(1, 2); U.swap(2, 3)
    if a in (4, 11): U.swap(1, 3); U.swap(0, 2)
    if a in (7, 11, 13, 14): U.x([0, 1, 2, 3])
    g = U.to_gate(); g.name = f"U{a}"
    return g.control(1)


# ---------- (A)QFT ----------
def iqft(qc, q, kmax=None):
    m = len(q)
    for i in range(m // 2):
        qc.swap(q[i], q[m - 1 - i])
    for j in range(m):
        for k in range(j):
            d = j - k
            if kmax is None or d <= kmax:
                qc.cp(-pi / 2 ** d, q[k], q[j])
        qc.h(q[j])


def add_init(qc, phase, work):
    qc.x(work[0])
    qc.h(phase)


def add_cu(qc, phase, work, N, a):
    for k in range(len(phase)):
        mult = pow(a, 2 ** k, N)
        if mult != 1:
            qc.append(ctrl_modmul(mult, N), [phase[k]] + list(work))


def order_finding_circuit(N, a, measure=True, kmax=None, own_qft=False):
    n = ceil(log2(N)); m = 2 * n
    qc = QuantumCircuit(m + n, m)
    phase = list(range(m)); work = list(range(m, m + n))
    add_init(qc, phase, work); qc.barrier()
    add_cu(qc, phase, work, N, a); qc.barrier()
    if kmax is None and not own_qft:
        qc.append(QFTGate(m).inverse(), phase)
    else:
        iqft(qc, phase, kmax)
    qc.barrier()
    if measure:
        qc.measure(phase, range(m))
    return qc


def semiclassical_circuit(N, a, kmax=None, cu=None):
    n = ceil(log2(N)); m = 2 * n
    cu = cu or ctrl_modmul
    c = QuantumRegister(1, "c"); w = QuantumRegister(n, "w")
    cr = ClassicalRegister(m, "y")
    qc = QuantumCircuit(c, w, cr)
    qc.x(w[0])
    for i in range(m):
        k = m - 1 - i
        qc.h(c[0])
        mult = pow(a, 2 ** k, N)
        if mult != 1:
            qc.append(cu(mult, N), [c[0], *w])
        for j in range(i):
            d = i - j
            if kmax is None or d <= kmax:
                with qc.if_test((cr[j], 1)):
                    qc.p(-pi / 2 ** d, c[0])
        qc.h(c[0])
        qc.measure(c[0], cr[i])
        if i < m - 1:
            qc.reset(c[0])
    return qc

def continued_fractions(num, den):
    co = []
    while den:
        q = num // den
        co.append(q)
        num, den = den, num % den
    return co


def convergents(co):
    p0, p1 = 0, 1
    q0, q1 = 1, 0
    for c in co:
        p = c * p1 + p0
        q = c * q1 + q0
        yield p, q
        p0, p1 = p1, p
        q0, q1 = q1, q


def recover_order(bitstring, N, a):
    m = len(bitstring)
    y = int(bitstring, 2)
    if y == 0:
        return None
    for s, r in convergents(continued_fractions(y, 2 ** m)):
        if r >= N:
            break
        if r > 0 and pow(a, r, N) == 1:
            return r
    return None


def true_order(a, N):
    r, x = 1, a % N
    while x != 1:
        x = (x * a) % N
        r += 1
    return r


def vote_order(counts, N, a):
    votes = Counter()
    for bs, cnt in counts.items():
        r = recover_order(bs, N, a)
        if r:
            votes[r] += cnt
    return (votes.most_common(1)[0][0] if votes else None), votes


def factors_from_order(a, r, N):
    """Повертає (фактори|None, причина)."""
    if r is None:
        return None, "період не відновлено"
    if r % 2:
        return None, f"r={r} непарний: a^(r/2) не визначено"
    x = pow(a, r // 2, N)
    if x == N - 1:
        return None, f"тривіальний корінь: a^(r/2) = {x} ≡ -1 (mod N)"
    p, q = gcd(x - 1, N), gcd(x + 1, N)
    if p in (1, N) and q in (1, N):
        return None, "gcd дав лише тривіальні дільники"
    return tuple(sorted({p, q} - {1, N})), f"a^(r/2) = {x}, gcd(x-1,N)={p}, gcd(x+1,N)={q}"


# ---------- запуск на Aer ----------
def run_circuit(qc, shots=4096, seed=42):
    sim = AerSimulator()
    t0 = time.perf_counter()
    tc = transpile(qc, sim, optimization_level=1)
    t1 = time.perf_counter()
    res = sim.run(tc, shots=shots, seed_simulator=seed).result()
    t2 = time.perf_counter()
    return res.get_counts(), t1 - t0, t2 - t1


# ---------- метрики схеми ----------
def flat_ops(circ):
    ops = Counter()

    def walk(c):
        for inst in c.data:
            op = inst.operation
            if op.name == "barrier":
                continue
            if getattr(op, "blocks", None):
                for b in op.blocks:
                    walk(b)
            else:
                ops[op.name] += 1
    walk(circ)
    return ops


def metrics(qc, keep_cu=False):
    """Кількість вентилів / 2-кубітних / глибина.
    keep_cu=False: повний розклад у {cx,u} (годиться для малих N).
    keep_cu=True : керовані U_a лишаються блоками ('unitary', рахуються окремо),
                   cp -> 2 CX, swap -> 3 CX (повний розклад 9-кубітних унітарок
                   для N=133 нереалістичний: ~1e5 CX на блок)."""
    t0 = time.perf_counter()
    if keep_cu:
        tc = qc.decompose(gates_to_decompose=["cp", "swap"])
    else:
        tc = transpile(qc, basis_gates=["cx", "u", "p", "measure", "reset", "if_else"],
                       optimization_level=1, seed_transpiler=1)
    tt = time.perf_counter() - t0
    ops = flat_ops(tc)
    cu = ops.get("unitary", 0)
    gates = sum(v for k, v in ops.items() if k not in ("measure", "reset", "unitary"))
    two_q = sum(ops.get(k, 0) for k in ("cx", "cz", "ecr"))
    return dict(qubits=qc.num_qubits, cu_blocks=cu, gates=gates, two_q=two_q,
                depth=tc.depth(), transpile_s=tt, ops=dict(ops))
