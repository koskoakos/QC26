from dataclasses import dataclass


def bit_reverse(value: int, bit_width: int) -> int:
    """Reverses the lowest `bit_width` bits of an integer."""
    reversed_val = 0
    for _ in range(bit_width):
        reversed_val = (reversed_val << 1) | (value & 1)
        value >>= 1
    return reversed_val


@dataclass(frozen=True)
class NWCParams:
    """Precomputed constants for Negative Wrapped Convolution in F_q[x]/(x^n + 1)."""
    q: int
    n: int
    psi: int
    psi_inv: int
    n_inv: int
    psi_bitrev: tuple[int, ...]
    psi_inv_bitrev: tuple[int, ...]

    @classmethod
    def create(cls, q: int, n: int, psi: int) -> "NWCParams":
        if n & (n - 1) != 0 or n <= 0:
            raise ValueError("Polynomial degree n must be a positive power of 2.")
        if (q - 1) % (2 * n) != 0:
            raise ValueError(f"2n={2*n} must divide q-1={q-1} for NWC roots to exist.")
        if pow(psi, n, q) != q - 1:
            raise ValueError(f"psi={psi} is not a primitive 2n-th root of unity mod {q}.")

        bits = n.bit_length() - 1
        psi_inv = pow(psi, -1, q)
        n_inv = pow(n, -1, q)

        # Precompute twiddle factors in bit-reversed order so CT-NTT and GS-INTT
        # avoid separate bit-reversal permutation passes.
        psi_bitrev = tuple(pow(psi, bit_reverse(i, bits), q) for i in range(n))
        psi_inv_bitrev = tuple(pow(psi_inv, bit_reverse(i, bits), q) for i in range(n))

        return cls(
            q=q,
            n=n,
            psi=psi,
            psi_inv=psi_inv,
            n_inv=n_inv,
            psi_bitrev=psi_bitrev,
            psi_inv_bitrev=psi_inv_bitrev,
        )


def naive_mul_nwc(a: list[int], b: list[int], q: int) -> list[int]:
    """O(n^2) schoolbook multiplication in F_q[x]/(x^n + 1)."""
    n = len(a)
    result = [0] * n
    for i, ai in enumerate(a):
        for j, bj in enumerate(b):
            prod = ai * bj
            if i + j < n:
                result[i + j] = (result[i + j] + prod) % q
            else:
                # Reduction rule: x^n ≡ -1 (mod x^n + 1)
                result[i + j - n] = (result[i + j - n] - prod) % q
    return result


def naive_ntt_nwc(coeffs: list[int], params: NWCParams) -> list[int]:
    """O(n^2) forward NWC NTT by direct evaluation at psi^(2k + 1)."""
    q, n, psi = params.q, params.n, params.psi
    transformed = [0] * n
    for k in range(n):
        root = pow(psi, 2 * k + 1, q)
        power = 1
        acc = 0
        for aj in coeffs:
            acc = (acc + aj * power) % q
            power = (power * root) % q
        transformed[k] = acc
    return transformed


def naive_intt_nwc(evals: list[int], params: NWCParams) -> list[int]:
    """O(n^2) inverse NWC NTT by definition."""
    q, n, psi_inv, n_inv = params.q, params.n, params.psi_inv, params.n_inv
    coeffs = [0] * n
    for j in range(n):
        # Term k requires psi^(-(2k+1)j) = psi^(-j) * (psi^(-2j))^k
        power = pow(psi_inv, j, q)
        step = pow(psi_inv, 2 * j, q)
        acc = 0
        for ek in evals:
            acc = (acc + ek * power) % q
            power = (power * step) % q
        coeffs[j] = (acc * n_inv) % q
    return coeffs


def naive_ntt_mul_nwc(a: list[int], b: list[int], params: NWCParams) -> list[int]:
    """Polynomial multiplication via O(n^2) definition-based NTT."""
    a_hat = naive_ntt_nwc(a, params)
    b_hat = naive_ntt_nwc(b, params)
    c_hat = [(x * y) % params.q for x, y in zip(a_hat, b_hat)]
    return naive_intt_nwc(c_hat, params)


def fast_ntt_ct(coeffs: list[int], params: NWCParams) -> list[int]:
    """O(n log n) in-place Cooley-Tukey forward NTT (normal -> bit-reversed order)."""
    q, n, twiddles = params.q, params.n, params.psi_bitrev
    a = list(coeffs)
    blocks = 1
    half_len = n // 2

    while blocks < n:
        for i in range(blocks):
            zeta = twiddles[blocks + i]
            start = 2 * i * half_len
            for j in range(start, start + half_len):
                u = a[j]
                v = (a[j + half_len] * zeta) % q
                a[j] = (u + v) % q
                a[j + half_len] = (u - v) % q
        blocks *= 2
        half_len //= 2
    return a


def fast_intt_gs(evals: list[int], params: NWCParams) -> list[int]:
    """O(n log n) in-place Gentleman-Sande inverse NTT (bit-reversed -> normal order)."""
    q, n, inv_twiddles, n_inv = params.q, params.n, params.psi_inv_bitrev, params.n_inv
    a = list(evals)
    blocks = n // 2
    half_len = 1

    while blocks >= 1:
        for i in range(blocks):
            zeta_inv = inv_twiddles[blocks + i]
            start = 2 * i * half_len
            for j in range(start, start + half_len):
                u = a[j]
                v = a[j + half_len]
                a[j] = (u + v) % q
                a[j + half_len] = ((u - v) * zeta_inv) % q
        blocks //= 2
        half_len *= 2

    return [(x * n_inv) % q for x in a]


def fast_ntt_mul_nwc(a: list[int], b: list[int], params: NWCParams) -> list[int]:
    """O(n log n) polynomial multiplication via Cooley-Tukey & Gentleman-Sande NTT."""
    a_hat = fast_ntt_ct(a, params)
    b_hat = fast_ntt_ct(b, params)
    c_hat = [(x * y) % params.q for x, y in zip(a_hat, b_hat)]
    return fast_intt_gs(c_hat, params)

# python-flint reference implementation (for benchmarking)
from functools import lru_cache
import flint
_WORD_LIMIT = 1 << 64


@lru_cache(maxsize=None)
def _flint_ring(q: int, n: int):
    """Returns (poly constructor, x^n + 1) for F_q[x], using nmod_poly when q fits a word."""
    if q < _WORD_LIMIT:
        make = lambda coeffs: flint.nmod_poly(coeffs, q)
    else:
        ctx = flint.fmpz_mod_poly_ctx(q)
        make = ctx
    modulus = make([1] + [0] * (n - 1) + [1])
    return make, modulus


def to_flint(coeffs: list[int], params: NWCParams):
    """Converts a coefficient list to a flint polynomial over F_q."""
    make, _ = _flint_ring(params.q, params.n)
    return make(coeffs)


def flint_mul_nwc_poly(fa, fb, params: NWCParams):
    """Multiplication in F_q[x]/(x^n + 1) on flint polynomials (no list conversion)."""
    _, modulus = _flint_ring(params.q, params.n)
    return (fa * fb) % modulus


def flint_mul_nwc(a: list[int], b: list[int], params: NWCParams) -> list[int]:
    """Multiplication in F_q[x]/(x^n + 1) via FLINT, with list <-> flint conversion."""
    c = flint_mul_nwc_poly(to_flint(a, params), to_flint(b, params), params)
    out = [int(x) for x in c.coeffs()]
    return out + [0] * (params.n - len(out))


# Benchmark: python NTT vs python-flint
def find_psi(q: int, n: int) -> int:
    """Finds a primitive 2n-th root of unity mod prime q."""
    if (q - 1) % (2 * n) != 0:
        raise ValueError(f"2n={2*n} does not divide q-1={q-1}.")
    e = (q - 1) // (2 * n)
    for g in range(2, q):
        psi = pow(g, e, q)
        if pow(psi, n, q) == q - 1:
            return psi
    raise ValueError("No primitive 2n-th root found (is q prime?).")


def _time(fn, min_time: float = 0.2) -> float:
    """Best-of-5 seconds per call, auto-scaling the loop count."""
    import timeit
    timer = timeit.Timer(fn)
    number, _ = timer.autorange()
    number = max(1, int(number * min_time / 0.2))
    return min(timer.repeat(repeat=5, number=number)) / number


def benchmark(q: int, sizes: list[int], naive_max_n: int = 256, seed: int = 0) -> list[dict]:
    import random
    rng = random.Random(seed)
    rows = []
    for n in sizes:
        params = NWCParams.create(q, n, find_psi(q, n))
        a = [rng.randrange(q) for _ in range(n)]
        b = [rng.randrange(q) for _ in range(n)]

        ref = flint_mul_nwc(a, b, params)
        assert fast_ntt_mul_nwc(a, b, params) == ref, f"fast NTT mismatch at n={n}"
        if n <= naive_max_n:
            assert naive_mul_nwc(a, b, q) == ref, f"schoolbook mismatch at n={n}"

        fa, fb = to_flint(a, params), to_flint(b, params)
        row = {
            "q": q,
            "n": n,
            "fast_ntt": _time(lambda: fast_ntt_mul_nwc(a, b, params)),
            "flint": _time(lambda: flint_mul_nwc(a, b, params)),
            "flint_core": _time(lambda: flint_mul_nwc_poly(fa, fb, params)),
        }
        if n <= naive_max_n:
            row["schoolbook"] = _time(lambda: naive_mul_nwc(a, b, q), min_time=0.05)
        rows.append(row)
    return rows


def _print_table(rows: list[dict]) -> None:
    us = lambda s: f"{s * 1e6:12.1f}" if s is not None else f"{'-':>12}"
    print(f"{'q':>12} {'n':>6} {'schoolbook':>12} {'fast_ntt':>12} {'flint':>12} {'flint_core':>12} {'ntt/flint':>10}")
    for r in rows:
        print(f"{r['q']:>12} {r['n']:>6} {us(r.get('schoolbook'))} {us(r['fast_ntt'])} "
              f"{us(r['flint'])} {us(r['flint_core'])} {r['fast_ntt'] / r['flint']:>9.1f}x")
    print("(times in microseconds per multiplication; flint = incl. list conversion, "
          "flint_core = flint polys only)")


if __name__ == "__main__":
    # Falcon prime (q-1 = 3 * 2^12) and a 30-bit NTT-friendly prime (q-1 = 119 * 2^23).
    _print_table(benchmark(12289, [64, 128, 256, 512, 1024, 2048]))
    print()
    _print_table(benchmark(998244353, [256, 1024, 4096, 16384]))
