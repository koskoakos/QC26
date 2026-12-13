import time
import random
import tracemalloc
import numpy as np
import matplotlib.pyplot as plt

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit.circuit.library import PhaseOracle, MCMTGate, ZGate, MCXGate
from qiskit_aer import AerSimulator


def build_phase_oracle_from_bitstrings(n: int, marked_bitstrings: list[str]) -> QuantumCircuit:
    """
    Універсальний генератор оракула O_f через зворотне перенесення фази (phase kickback)
    з допоміжним кубітом у стані |->.
    У Qiskit порядок кубітів little-endian: q[0] - молодший біт (x_n), q[n-1] - старший (x_1).
    """
    qr = QuantumRegister(n, 'x')
    anc = QuantumRegister(1, 'anc')
    qc = QuantumCircuit(qr, anc, name='O_f')

    for bstr in marked_bitstrings:
        rev_bstr = bstr[::-1]
        for idx, bit in enumerate(rev_bstr):
            if bit == '0':
                qc.x(qr[idx])
        
        qc.mcx(list(qr), anc[0])
        
        for idx, bit in enumerate(rev_bstr):
            if bit == '0':
                qc.x(qr[idx])
                
    return qc

def build_diffuser(n: int, mc_mode: str = 'noancilla') -> QuantumCircuit:
    """
    Оператор дифузії D = H^n (2|0><0| - I) H^n.
    mc_mode: 'noancilla' (O(n^2) без допоміжних) або 'v-chain' (O(n) з чистими анцілами).
    """
    qr = QuantumRegister(n, 'x')
    num_anc = max(0, n - 3) if mc_mode == 'v-chain' else 0
    if num_anc > 0:
        anc = QuantumRegister(num_anc, 'd_anc')
        qc = QuantumCircuit(qr, anc, name=f'D_{mc_mode}')
    else:
        qc = QuantumCircuit(qr, name=f'D_{mc_mode}')

    qc.h(qr)
    qc.x(qr)
    
    qc.h(qr[-1])
    if num_anc > 0:
        qc.mcx(list(qr[:-1]), qr[-1], ancilla_qubits=list(anc), mode='v-chain')
    else:
        qc.mcx(list(qr[:-1]), qr[-1], mode='noancilla')
    qc.h(qr[-1])

    qc.x(qr)
    qc.h(qr)
    return qc

def run_task_1b():
    print("\n=== ЗАВДАННЯ 1б: Аналіз 4 проміжних станів (n=3, N=8, M=1, ціль='101') ===")
    n = 3
    target = '101'
    qr = QuantumRegister(n, 'x')
    anc = QuantumRegister(1, 'anc')
    
    qc = QuantumCircuit(qr, anc)
    qc.x(anc[0])
    qc.h(anc[0])
    qc.h(qr)
    
    # Стан 1: рівномірна суперпозиція
    sv1 = Statevector.from_instruction(qc)
    amps1 = sv1.data[:2**n] * np.sqrt(2)
    print("Стан 1 (після H^n): амплітуди робочого регістра =", np.round(amps1.real, 4))
    print("  Середня амплітуда =", np.round(np.mean(amps1.real), 4))

    # Стан 2: після дії фазового оракула O_f на 1-й ітерації
    oracle = build_phase_oracle_from_bitstrings(n, [target])
    qc.compose(oracle, inplace=True)
    sv2 = Statevector.from_instruction(qc)
    amps2 = sv2.data[:2**n] * np.sqrt(2)
    print("Стан 2 (після O_f): амплітуди =", np.round(amps2.real, 4))
    print("  Середня амплітуда =", np.round(np.mean(amps2.real), 4))

    # Стан 3: після дії дифузії D на 1-й ітерації
    diffuser = build_diffuser(n)
    qc.compose(diffuser, qr, inplace=True)
    sv3 = Statevector.from_instruction(qc)
    amps3 = sv3.data[:2**n] * np.sqrt(2)
    print("Стан 3 (після D, k=1): амплітуди =", np.round(amps3.real, 4))
    print(f"  Ймовірність цілі '{target}' після k=1: {abs(amps3[int(target, 2)])**2:.4f}")

    # Стан 4: після оптимальних R=2 ітерацій
    qc.compose(oracle, inplace=True)
    qc.compose(diffuser, qr, inplace=True)
    sv4 = Statevector.from_instruction(qc)
    amps4 = sv4.data[:2**n] * np.sqrt(2)
    probs4 = np.abs(amps4)**2
    
    theta = np.arcsin(np.sqrt(1 / 2**n))
    p_theor = np.sin((2 * 2 + 1) * theta)**2
    
    qc_meas = qc.copy()
    cr = ClassicalRegister(n, 'c')
    qc_meas.add_register(cr)
    qc_meas.measure(qr, cr)
    sim = AerSimulator()
    counts = sim.run(transpile(qc_meas, sim), shots=4096).result().get_counts()
    p_emp = counts.get(target, 0) / 4096
    
    print(f"Стан 4 (фінальний, R=2):")
    print(f"  Теоретична ймовірність sin^2(5*theta) = {p_theor:.4f}")
    print(f"  Точна ймовірність за вектором стану   = {probs4[int(target, 2)]:.4f}")
    print(f"  Емпірична частота (4096 shots)       = {p_emp:.4f}")

def build_reversible_oracle_f1() -> QuantumCircuit:
    """
    Оборотний квантовий оракул для f1(x) варіанта 2 (n=4):
    f1(x) = (x1 | x2) & (~x1 | x3) & (~x2 | ~x3) & (x3 ^ x4) & x4
    Використовує оборотне обчислення кожної диз'юнкції/XOR у робочі анціли (compute-uncompute)
    та фазове перенесення на цільовий кубіт у стані |->.
    """
    # x[0]=x4, x[1]=x3, x[2]=x2, x[3]=x1 (little-endian)
    x = QuantumRegister(4, 'x')
    w = QuantumRegister(4, 'clause_anc')
    out = QuantumRegister(1, 'out')
    qc = QuantumCircuit(x, w, out, name='Oracle_f1')

    # 1. w[0] = (x1 OR x2) = ~(~x1 AND ~x2)
    qc.x([x[3], x[2]])
    qc.ccx(x[3], x[2], w[0])
    qc.x([x[3], x[2], w[0]])

    # 2. w[1] = (~x1 OR x3) = ~(x1 AND ~x3)
    qc.x(x[1])
    qc.ccx(x[3], x[1], w[1])
    qc.x([x[1], w[1]])

    # 3. w[2] = (~x2 OR ~x3) = ~(x2 AND x3)
    qc.ccx(x[2], x[1], w[2])
    qc.x(w[2])

    # 4. w[3] = (x3 XOR x4)
    qc.cx(x[1], w[3])
    qc.cx(x[0], w[3])

    # 5. w[0] & w[1] & w[2] & w[3] & x4 -> out
    qc.mcx([w[0], w[1], w[2], w[3], x[0]], out[0])

    # Uncompute
    qc.cx(x[0], w[3])
    qc.cx(x[1], w[3])

    qc.x(w[2])
    qc.ccx(x[2], x[1], w[2])

    qc.x([x[1], w[1]])
    qc.ccx(x[3], x[1], w[1])
    qc.x(x[1])

    qc.x([x[3], x[2], w[0]])
    qc.ccx(x[3], x[2], w[0])
    qc.x([x[3], x[2]])

    return qc

def run_task_1v():
    print("\n=== ЗАВДАННЯ 1в: Оракул f1(x) варіанта 2 (n=4, N=16, M=1) ===")
    oracle_f1 = build_reversible_oracle_f1()
    diffuser = build_diffuser(4)
    sim = AerSimulator()
    
    ks = [0, 1, 2, 3, 4, 5]
    probs_succ = []
    best_x = None

    for k in ks:
        x = QuantumRegister(4, 'x')
        w = QuantumRegister(4, 'clause_anc')
        out = QuantumRegister(1, 'out')
        c = ClassicalRegister(4, 'c')
        qc = QuantumCircuit(x, w, out, c)

        # Ініціалізація
        qc.x(out[0])
        qc.h(out[0])
        qc.h(x)

        for _ in range(k):
            qc.compose(oracle_f1, inplace=True)
            qc.compose(diffuser, x, inplace=True)

        qc.measure(x, c)
        counts = sim.run(transpile(qc, sim), shots=4096).result().get_counts()
        
        # x* = '0101' (x1=0, x2=1, x3=0, x4=1)
        p = counts.get('0101', 0) / 4096
        probs_succ.append(p)
        if k == 3:
            best_x = max(counts, key=counts.get)
        print(f"  k = {k}: P_succ = {p:.4f} | Топ стан: {max(counts, key=counts.get)}")

    print(f"Знайдений розв'язок при R=3: x* = {best_x} (очікувано 0101)")

    plt.figure(figsize=(8, 4.5))
    plt.plot(ks, probs_succ, marker='o', linewidth=2, label='Емпірична $P_{succ}(k)$')
    plt.axvline(x=3, color='red', linestyle='--', label='Оптимальне $R = 3$ ($x^* = 0101$)')
    plt.scatter([3], [probs_succ[3]], color='red', s=100, zorder=5)
    plt.title('Залежність ймовірності успіху $P_{succ}(k)$ для $f_1(x)$ (Варіант 2, $n=4$)')
    plt.xlabel('Кількість ітерацій $k$')
    plt.ylabel('Ймовірність успіху $P_{succ}(k)$')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('task1v_psucc.png', dpi=150)
    print("Графік збережено у 'task1v_psucc.png'.")


def build_reversible_oracle_f2() -> QuantumCircuit:
    """
    Оборотний оракул для f2(x) варіанта 2 (n=4, M=3 розв'язки: 0011, 0101, 1100):
    f2(x) = (x1 ^ x4) & (x2 ^ x3) & (~x1 | x2)
    """
    x = QuantumRegister(4, 'x') # x[0]=x4, x[1]=x3, x[2]=x2, x[3]=x1
    w = QuantumRegister(3, 'w')
    out = QuantumRegister(1, 'out')
    qc = QuantumCircuit(x, w, out, name='Oracle_f2')

    # w[0] = x1 ^ x4
    qc.cx(x[3], w[0])
    qc.cx(x[0], w[0])

    # w[1] = x2 ^ x3
    qc.cx(x[2], w[1])
    qc.cx(x[1], w[1])

    # w[2] = ~x1 | x2 = ~(x1 & ~x2)
    qc.x(x[2])
    qc.ccx(x[3], x[2], w[2])
    qc.x([x[2], w[2]])

    # out ^= w[0] & w[1] & w[2]
    qc.mcx([w[0], w[1], w[2]], out[0])

    # Uncompute
    qc.x([x[2], w[2]])
    qc.ccx(x[3], x[2], w[2])
    qc.x(x[2])

    qc.cx(x[1], w[1])
    qc.cx(x[2], w[1])

    qc.cx(x[0], w[0])
    qc.cx(x[3], w[0])

    return qc

def check_f2_classical(bstr: str) -> bool:
    x1, x2, x3, x4 = [int(b) for b in bstr]
    return bool((x1 ^ x4) and (x2 ^ x3) and ((not x1) or x2))

def run_task_2a():
    print("\n=== ЗАВДАННЯ 2а: Ефект суфле (M=3) та алгоритм BBHT (1998) ===")
    oracle_f2 = build_reversible_oracle_f2()
    diffuser = build_diffuser(4)
    sim = AerSimulator()

    # 1. R = 3 (оптимальному для M=1, але надмірному для M=3)
    for k in [1, 2, 3]:
        x = QuantumRegister(4, 'x')
        w = QuantumRegister(3, 'w')
        out = QuantumRegister(1, 'out')
        c = ClassicalRegister(4, 'c')
        qc = QuantumCircuit(x, w, out, c)
        qc.x(out[0]); qc.h(out[0]); qc.h(x)
        for _ in range(k):
            qc.compose(oracle_f2, inplace=True)
            qc.compose(diffuser, x, inplace=True)
        qc.measure(x, c)
        counts = sim.run(transpile(qc, sim), shots=4096).result().get_counts()
        p_any = sum(counts.get(s, 0) for s in ['0011', '0101', '1100']) / 4096
        print(f"  f2(x) при k={k} ітераціях: сумарна P_succ = {p_any:.4f}")

    # 2. BBHT, 1998
    def bbht_search_one(lam=1.25):
        m = 1.0
        N = 16
        oracle_calls = 0
        while True:
            k = random.randint(0, int(np.floor(m)))
            x = QuantumRegister(4, 'x')
            w = QuantumRegister(3, 'w')
            out = QuantumRegister(1, 'out')
            c = ClassicalRegister(4, 'c')
            qc = QuantumCircuit(x, w, out, c)
            qc.x(out[0]); qc.h(out[0]); qc.h(x)
            for _ in range(k):
                qc.compose(oracle_f2, inplace=True)
                qc.compose(diffuser, x, inplace=True)
            qc.measure(x, c)
            oracle_calls += k + 1
            res = list(sim.run(transpile(qc, sim), shots=1).result().get_counts().keys())[0]
            if check_f2_classical(res):
                return res, oracle_calls
            m = min(lam * m, np.sqrt(N))

    found_solutions = set()
    total_calls = 0
    while len(found_solutions) < 3:
        sol, calls = bbht_search_one()
        found_solutions.add(sol)
        total_calls += calls

    print(f"  BBHT знайшов усі розв'язки f2(x)=1 без знання M: {sorted(found_solutions)} (за {total_calls} викликів оракула)")

def run_task_2b():
    print("\n=== ЗАВДАННЯ 2б: Порівняння ресурсів MCZ (noancilla vs v-chain) ===")
    sim = AerSimulator()
    basis = ['cx', 'rz', 'sx', 'x']
    
    print(f"{'n':<4} | {'Режим':<10} | {'Кубітів':<8} | {'2Q (CX) вентилів':<17} | {'Глибина':<10} | {'Час сим. (с)':<12}")
    print("-" * 75)
    
    for n in [4, 6, 8, 10]:
        for mode in ['noancilla', 'v-chain']:
            diff = build_diffuser(n, mc_mode=mode)
            qc = QuantumCircuit(diff.num_qubits, n)
            qc.h(range(n))
            qc.compose(diff, inplace=True)
            qc.measure(range(n), range(n))
            
            t_qc = transpile(qc, basis_gates=basis, optimization_level=2)
            ops = t_qc.count_ops()
            cx_count = ops.get('cx', 0)
            depth = t_qc.depth()
            
            t0 = time.perf_counter()
            sim.run(t_qc, shots=1024).result()
            dt = time.perf_counter() - t0
            
            print(f"{n:<4} | {mode:<10} | {t_qc.num_qubits:<8} | {cx_count:<17} | {depth:<10} | {dt:<12.4f}")

def run_task_3(n_max: int = 16):
    print(f"\n=== ЗАВДАННЯ 3: Масштабування симуляції для n = 3..{n_max} ===")
    sim = AerSimulator(method='statevector')
    ns = list(range(3, n_max + 1))
    times = []
    memories_mb = []

    for n in ns:
        N = 2**n
        R = int(np.floor((np.pi / 4) * np.sqrt(N)))
        target = '1' * n
        
        qc = QuantumCircuit(n)
        qc.h(range(n))
        
        # Один гровер
        grover_iter = QuantumCircuit(n)
        # Оракул |11...1>
        grover_iter.h(n - 1)
        grover_iter.mcx(list(range(n - 1)), n - 1)
        grover_iter.h(n - 1)
        # Дифузія
        grover_iter.h(range(n))
        grover_iter.x(range(n))
        grover_iter.h(n - 1)
        grover_iter.mcx(list(range(n - 1)), n - 1)
        grover_iter.h(n - 1)
        grover_iter.x(range(n))
        grover_iter.h(range(n))

        for _ in range(R):
            qc.compose(grover_iter, inplace=True)
        qc.save_statevector()

        t_qc = transpile(qc, sim)
        
        tracemalloc.start()
        t0 = time.perf_counter()
        sim.run(t_qc).result()
        dt = time.perf_counter() - t0
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        times.append(dt)
        memories_mb.append(peak_mem / (1024 * 1024))
        print(f"  n={n:<2} (N={N:<6}, R={R:<3}): час = {dt:.4f} с, пік RAM = {memories_mb[-1]:.2f} МБ")

    # Теоретична крива O(2^(1.5n)), нормована до останньої точки
    theor = np.array([2**(1.5 * n) for n in ns], dtype=float)
    theor = theor * (times[-1] / theor[-1])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].plot(ns, times, 'o-', label='Експеримент')
    axes[0, 0].plot(ns, theor, '--', label='$O(2^{1.5n})$')
    axes[0, 0].set_title('Час симуляції (лін)')
    axes[0, 0].set_xlabel('n'); axes[0, 0].set_ylabel('Час (с)'); axes[0, 0].legend(); axes[0, 0].grid(True)

    axes[0, 1].semilogy(ns, times, 'o-', label='Експеримент')
    axes[0, 1].semilogy(ns, theor, '--', label='$O(2^{1.5n})$')
    axes[0, 1].set_title('Час симуляції (лог)')
    axes[0, 1].set_xlabel('n'); axes[0, 1].set_ylabel('Час (с)'); axes[0, 1].legend(); axes[0, 1].grid(True)

    axes[1, 0].plot(ns, memories_mb, 's-', color='green')
    axes[1, 0].set_title('Пікова пам\'ять RAM (лін)')
    axes[1, 0].set_xlabel('n'); axes[1, 0].set_ylabel('МБ'); axes[1, 0].grid(True)

    axes[1, 1].semilogy(ns, memories_mb, 's-', color='green')
    axes[1, 1].set_title('Пікова пам\'ять RAM (лог)')
    axes[1, 1].set_xlabel('n'); axes[1, 1].set_ylabel('МБ'); axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig('task3_scaling.png', dpi=150)
    print("Графіки у 'task3_scaling.png'.")

if __name__ == '__main__':
    run_task_1b()
    run_task_1v()
    run_task_2a()
    run_task_2b()
    run_task_3(n_max=15)