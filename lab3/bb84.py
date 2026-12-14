# -*- coding: utf-8 -*-
"""
BB84: програмна модель протоколу, атаки та шум каналу (Qiskit 2.x + Qiskit Aer).

Кожен раунд передачі -- окрема квантова схема на 1 кубіті (або на 2 кубітах
для атаки CNOT), як вимагає завдання. Щоб 10^5..10^6 раундів рахувались швидко,
раунди з однаковою конфігурацією (біт, базиси, дії Єви, шум) групуються:
відповідна схема будується один раз і виконується на AerSimulator з кількістю
shots = кількість таких раундів (memory=True), а результати окремих shots
роздаються цим раундам. Кожен shot -- незалежний запуск тієї самої схеми,
тож це рівно те саме, що запускати кожен раунд окремо.

Бібліотечне: QuantumCircuit, AerSimulator, transpile, Statevector/partial_trace
(лише для аналітичної перевірки в Завданні 2в), numpy/scipy/matplotlib.
Власне: усе інше в цьому файлі (кодування станів, канал, атаки, просіювання,
контрольна вибірка, QBER, оцінка інформації Єви, розрахунок N).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister, transpile
from qiskit_aer import AerSimulator

Z, X = 0, 1                      # B+ (прямолінійний) і Bx (діагональний)
BASIS_NAME = {Z: "B+", X: "Bx"}
STATE_NAME = {(0, Z): "|0>", (1, Z): "|1>", (0, X): "|+>", (1, X): "|->"}

_SIM = AerSimulator(method="statevector")


# ---------------------------------------------------------------- варіанти
def _bases(s: str):
    return [Z if t == "+" else X for t in s.split()]


VARIANTS = {
    1: dict(bA="101100101101", bA_basis="+ x x + x + + x + x + x", bB_basis="+ + x + + x + + x x + +", delta=0.20, q=0.02, p_eve=0.4),
    2: dict(bA="011010011010", bA_basis="x + + x + x + x + x x +", bB_basis="x x + + + x + + x x + x", delta=0.25, q=0.03, p_eve=0.5),
    3: dict(bA="110010110100", bA_basis="+ x + x + + x x + x x +", bB_basis="+ + x x + x x + + x + x", delta=0.20, q=0.04, p_eve=0.6),
    4: dict(bA="010111001011", bA_basis="x + x + x x + + x + x +", bB_basis="x x + x x + + x x + + +", delta=0.30, q=0.02, p_eve=0.3),
    5: dict(bA="100110100110", bA_basis="+ + x x + x + x x + + x", bB_basis="+ x x + + x x x + + x +", delta=0.25, q=0.05, p_eve=0.5),
    6: dict(bA="001101011100", bA_basis="x x + + x + x + x x + +", bB_basis="x + + x + + x x + x x +", delta=0.20, q=0.03, p_eve=0.7),
    7: dict(bA="111001001010", bA_basis="+ x + x x + + x x + + x", bB_basis="+ + x x + x x + + x + x", delta=0.30, q=0.04, p_eve=0.4),
    8: dict(bA="011100110010", bA_basis="x + + x x + x x + + x +", bB_basis="x x + + x + + x x + x x", delta=0.25, q=0.02, p_eve=0.6),
}


def variant(k: int):
    v = VARIANTS[k]
    return dict(bits=[int(c) for c in v["bA"]], a_bases=_bases(v["bA_basis"]),
                b_bases=_bases(v["bB_basis"]), delta=v["delta"], q=v["q"], p_eve=v["p_eve"])


# ------------------------------------------------- квантові схеми одного раунду
def prepare(qc: QuantumCircuit, q, bit: int, basis: int):
    """Аліса: |0>,|1> (B+) або |+>,|-> (Bx) = H|0>, H|1>."""
    if bit:
        qc.x(q)
    if basis == X:
        qc.h(q)


def measure_in(qc: QuantumCircuit, q, basis: int, c):
    """Вимірювання в B+ (Z) або в Bx (H, потім Z)."""
    if basis == X:
        qc.h(q)
    qc.measure(q, c)


def round_circuit(bit, a_basis, b_basis, attack=None, eve_basis=Z, noise=False, noise_gate="x"):
    """Одна передача.
    attack=None        -- 1 кубіт: Аліса -> [шум] -> Боб.
    attack="ir"        -- 1 кубіт: Аліса -> Єва вимірює в eve_basis (mid-circuit),
                          кубіт уже в стані виміряного базисного вектора і йде далі
                          ("повторне надсилання") -> [шум] -> Боб.
    attack="cnot"      -- 2 кубіти: CNOT(Аліса -> анцила Єви |0>_E) -> [шум] -> Боб;
                          анцилу Єва вимірює в B+.
    Класичні біти: c_bob[0], c_eve[0] (якщо є)."""
    qa = QuantumRegister(1, "ch")
    cb = ClassicalRegister(1, "bob")
    regs = [qa]
    qe = None
    if attack == "cnot":
        qe = QuantumRegister(1, "eve")
        regs.append(qe)
    qc = QuantumCircuit(*regs)
    ce = None
    if attack in ("ir", "cnot"):
        ce = ClassicalRegister(1, "evec")
        qc.add_register(ce)
    qc.add_register(cb)

    prepare(qc, qa[0], bit, a_basis)
    qc.barrier()
    if attack == "ir":
        measure_in(qc, qa[0], eve_basis, ce[0])   # Єва вимірює
        if eve_basis == X:                         # і готує новий кубіт у виміряному стані
            qc.h(qa[0])
        qc.barrier()
    elif attack == "cnot":
        qc.cx(qa[0], qe[0])
        qc.barrier()
    if noise:
        getattr(qc, noise_gate)(qa[0])             # шумовий канал
        qc.barrier()
    measure_in(qc, qa[0], b_basis, cb[0])
    if attack == "cnot":
        qc.measure(qe[0], ce[0])                   # Єва -- у B+ після оголошення базисів
    return qc


_CACHE = {}


def _compiled(cfg):
    """Схема раунду для конфігурації cfg, транспільована один раз (кеш)."""
    if cfg not in _CACHE:
        _CACHE[cfg] = transpile(round_circuit(*cfg), _SIM, optimization_level=0)
    return _CACHE[cfg]


def run_grouped(configs):
    """configs: список кортежів (bit, a_basis, b_basis, attack, eve_basis, noise, noise_gate).
    Повертає (bob_bits, eve_bits) -- масиви результатів по раундах (eve=-1, якщо Єви нема)."""
    groups = defaultdict(list)
    for i, cfg in enumerate(configs):
        groups[cfg].append(i)
    keys = list(groups)
    tcircs = [_compiled(k) for k in keys]
    bob = np.full(len(configs), -1, dtype=int)
    eve = np.full(len(configs), -1, dtype=int)
    # один виклик Aer на групу: shots = кількість раундів цієї конфігурації
    for tc, k in zip(tcircs, keys):
        mem = _SIM.run(tc, shots=len(groups[k]), memory=True,
                       seed_simulator=int(np.random.randint(0, 2**31 - 1))).result().get_memory()
        idx = groups[k]
        has_eve = k[3] in ("ir", "cnot")
        for j, m in zip(idx, mem):
            # memory: регістри справа наліво в порядку додавання -> "bob evec" або "bob"
            parts = m.split()
            bob[j] = int(parts[0])
            if has_eve:
                eve[j] = int(parts[1])
    return bob, eve


# ------------------------------------------------------------- сеанс протоколу
@dataclass
class Session:
    bits: np.ndarray
    a_bases: np.ndarray
    b_bases: np.ndarray
    bob: np.ndarray
    eve: np.ndarray
    intercepted: np.ndarray
    eve_bases: np.ndarray
    noise: np.ndarray
    sifted_idx: np.ndarray = field(default=None)
    test_idx: np.ndarray = field(default=None)
    key_idx: np.ndarray = field(default=None)

    # --- просіювання і контрольна вибірка
    def sift(self, delta, rng):
        self.sifted_idx = np.flatnonzero(self.a_bases == self.b_bases)
        K = len(self.sifted_idx)
        t = math.ceil(delta * K)
        perm = rng.permutation(K)
        self.test_idx = np.sort(self.sifted_idx[perm[:t]])
        self.key_idx = np.sort(self.sifted_idx[perm[t:]])
        return self

    def qber_test(self):
        i = self.test_idx
        return float(np.mean(self.bits[i] != self.bob[i])) if len(i) else float("nan")

    def qber_sifted(self, basis=None):
        i = self.sifted_idx
        if basis is not None:
            i = i[self.a_bases[i] == basis]
        return float(np.mean(self.bits[i] != self.bob[i])) if len(i) else float("nan")

    def eve_guess(self, rng):
        """Біт, який Єва приписує кожному раунду. Якщо Єва раунд не перехопила,
        вона вгадує навмання (0/1 з імовірністю 1/2)."""
        g = self.eve.copy()
        miss = g < 0
        g[miss] = rng.integers(0, 2, miss.sum())
        return g

    def eve_stats(self, rng, idx=None):
        i = self.sifted_idx if idx is None else idx
        g = self.eve_guess(rng)
        guessed = float(np.mean(g[i] == self.bits[i])) if len(i) else float("nan")
        # "знає напевно": перехопила і її базис збігся з базисом Аліси (лише для IR)
        known = float(np.mean(self.intercepted[i] & (self.eve_bases[i] == self.a_bases[i]))) if len(i) else float("nan")
        return guessed, known


def run_session(N, rng, attack=None, p_eve=0.0, q_noise=0.0, noise_gate="x",
                bits=None, a_bases=None, b_bases=None, eve_bases=None):
    """Повний сеанс з N передачами. attack: None | 'ir' | 'cnot'."""
    bits = rng.integers(0, 2, N) if bits is None else np.asarray(bits)
    a_bases = rng.integers(0, 2, N) if a_bases is None else np.asarray(a_bases)
    b_bases = rng.integers(0, 2, N) if b_bases is None else np.asarray(b_bases)
    N = len(bits)
    intercepted = (rng.random(N) < p_eve) if attack else np.zeros(N, bool)
    if eve_bases is None:
        eve_bases = rng.integers(0, 2, N) if attack == "ir" else np.zeros(N, int)
    noise = rng.random(N) < q_noise
    cfgs = [(int(bits[i]), int(a_bases[i]), int(b_bases[i]),
             attack if intercepted[i] else None, int(eve_bases[i]) if intercepted[i] else Z,
             bool(noise[i]), noise_gate) for i in range(N)]
    bob, eve = run_grouped(cfgs)
    return Session(bits, a_bases, b_bases, bob, eve, intercepted, np.asarray(eve_bases), noise)


# ------------------------------------------------------- теорія
def qber_theory(p_eve, q_noise, attack="ir", noise_gate="x"):
    """Теоретичний QBER на просіяному ключі.
    Без шуму обидві атаки дають p_eve/4: у половині перехоплених раундів стан Аліси
    руйнується (IR: Єва в чужому базисі; CNOT: раунди Bx стають станом Белла),
    і тоді Боб отримує випадковий біт (помилка 1/2).
    Шум X перевертає лише стани B+ (X|+>=|+>, X|->=-|->), тому діє тільки на ті раунди,
    де в каналі йде базисний стан B+ і Боб міряє в B+:
      IR  : B+ : (p/2)(1/2) + (1-p/2) q ;  Bx : p/4          -> p/4 + (1-p/2) q/2
      CNOT: B+ : q (Єва копіює, стан не змінюється) ; Bx : p/2 -> p/4 + q/2
    Шум Y перевертає обидва базиси (для порівняння): IR -> p/4 + (1-p/2) q ; CNOT -> p/4 + (1-p/2) q."""
    p, q = p_eve, q_noise
    if noise_gate == "y":
        return p / 4 + (1 - p / 2) * q
    if attack == "cnot":
        return p / 4 + q / 2
    return p / 4 + (1 - p / 2) * q / 2


def p_eve_threshold(q_noise, qber_max=0.11, attack="ir"):
    """p_eve, за якого теоретичний QBER досягає порогу qber_max."""
    if attack == "cnot":
        return (qber_max - q_noise / 2) * 4
    return (qber_max - q_noise / 2) / ((1 - q_noise) / 4)


def eve_guess_theory(p_eve, attack="ir"):
    """Частка бітів просіяного ключа, які Єва вгадала (неперехоплені -- навмання)."""
    return p_eve * 0.75 + (1 - p_eve) * 0.5


# ------------------------------------------------- мінімальне N для ключа L
def p_success(N, L, delta):
    """P(K - ceil(delta*K) >= L), K ~ Bin(N, 1/2) -- точне біноміальне."""
    from scipy.stats import binom
    ks = np.arange(N + 1)
    ok = ks - np.ceil(delta * ks) >= L
    return float(binom.pmf(ks[ok], N, 0.5).sum())


def min_N(L, delta, target=0.99):
    """Мінімальне N з P(успіх) > target (точно, через біноміальний розподіл)."""
    k_min = next(k for k in range(L, 10 * L) if k - math.ceil(delta * k) >= L)
    lo = 2 * k_min
    N = lo
    while p_success(N, L, delta) <= target:
        N += 1
    return N, k_min


def min_N_normal(L, delta, target=0.99):
    """Наближення нормальним розподілом: N/2 - z*sqrt(N)/2 >= K_min."""
    from scipy.stats import norm
    k_min = next(k for k in range(L, 10 * L) if k - math.ceil(delta * k) >= L)
    z = norm.ppf(target)
    # розв'язок квадратного рівняння відносно s = sqrt(N): s^2 - z s - 2 k_min >= 0
    s = (z + math.sqrt(z * z + 8 * k_min)) / 2
    return s * s, k_min
