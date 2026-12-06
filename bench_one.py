import os, sys, json, time, resource
from shor_core import *
NS = {4:15, 5:21, 6:35, 7:77, 8:143, 9:299, 10:589, 11:1147, 12:2501}
def pick_base(N):
    for a in range(2, N):
        if gcd(a, N) == 1:
            r = true_order(a, N)
            if r % 2 == 0 and pow(a, r // 2, N) != N - 1:
                return a
n, variant, shots = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
_ram = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
#resource.setrlimit(resource.RLIMIT_AS, (int(0.85 * _ram), int(0.85 * _ram)))
N = NS[n]; a = pick_base(N)
t0 = time.perf_counter()
qc = order_finding_circuit(N, a) if variant == "std" else semiclassical_circuit(N, a)
t1 = time.perf_counter()
counts, tc, tr = run_circuit(qc, shots)
r, v = vote_order(counts, N, a); f, why = factors_from_order(a, r, N)
print("RESULT " + json.dumps(dict(n=n, N=N, a=a, variant=variant, qubits=qc.num_qubits,
      build=round(t1 - t0, 2), transpile=round(tc, 2), run=round(tr, 2), total=round(time.perf_counter() - t0, 2),
      rss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), r_q=r, factors=f, ok=bool(f and len(f) == 2))), flush=True)
