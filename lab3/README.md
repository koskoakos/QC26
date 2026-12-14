# Комп'ютерний практикум №3 — протокол BB84 (варіант 2)

## Встановлення
Python >= 3.10:

    pip install -r requirements.txt

## Запуск
Усі завдання 1–3 для варіанта (кілька хвилин):

    python run_all.py --variant 2            # seed за замовчуванням 2026

Результати з'являються в `results/variant_2/`:
- `results.json` — усі числа (QBER, N_min, частки Єви тощо);
- `table12.tex` — таблиця 12 раундів (завдання 1б);
- `fig_N.png`, `fig_qber_peve.png` — графіки (1в, 3б);
- `circ_*.png` — схеми раундів.

## Звіт
    python report/gen_report.py 2
    cd report && xelatex report.tex && xelatex report.tex

Потрібен XeLaTeX з polyglossia і шрифтами DejaVu.

## Структура
- `bb84.py` — власна модель протоколу: приготування/вимірювання, схеми раундів (без Єви, intercept–resend, CNOT, шум X), пакетний запуск в Aer, просіювання, QBER, теорія, розрахунок N_min.
- `run_all.py` — експерименти завдань 1–3 і графіки.
- Бібліотечне: Qiskit (QuantumCircuit, transpile, Statevector, partial_trace), Qiskit Aer (AerSimulator), NumPy, SciPy, Matplotlib.
