import subprocess, json, sys
LIMIT, SHOTS = 600, 256
out = []
for variant in ("semi", "std"):
    for n in range(4, 13):
        print(f'>>> {variant} n={n} ...', flush=True)
        try:
            p = subprocess.run([sys.executable, "bench_one.py", str(n), variant, str(SHOTS)],
                               capture_output=True, text=True, timeout=LIMIT)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            if line:
                rec = json.loads(line[0][7:]); rec["status"] = "ok" if rec["ok"] else "no_factor"
            else:
                rec = dict(n=n, variant=variant, status="error", err=(p.stderr or "")[-200:].strip())
        except subprocess.TimeoutExpired:
            rec = dict(n=n, variant=variant, status="timeout")
        print(rec, flush=True); out.append(rec)
        json.dump(out, open("bench_results.json", "w"))
        if rec["status"] in ("timeout", "error"):
            break
