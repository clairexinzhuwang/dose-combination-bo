"""Trials of cKG with the efficacy models of engine.py (Tables S17 and S18).
usage: run.py NPROC LO HI MODELS SCENARIOS      (trials LO to HI - 1; LO and HI multiples of 25; SCENARIOS: main or other; files already in out/ are not rerun)
Table S17: run.py 8 1000 5000 D1,D0,B,AT main      Table S18: run.py 8 0 1000 D1,D0 other"""
import csv, os, re, subprocess, sys, time
from pathlib import Path
import engine as N
OUT = N.HERE / "out"; BLK = 25


def guard():
    m = re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout); sw = float(m.group(1)) if m else 0.
    st = os.statvfs(str(N.HERE)); fr = st.f_bavail * st.f_frsize / 2 ** 30
    return f"swap {sw:.0f} MB, free disk {fr:.0f} GiB" if sw > 3000 or fr < 8 else ""


def block(a):
    n, arm, lo, hi = a; p = OUT / f"{n}__{arm}__{lo:05d}.csv"
    if p.exists(): return p.name, 0.
    t = time.time(); R = [N.one(n, arm, r) for r in range(lo, hi)]; tmp = p.with_suffix(".part")
    with open(tmp, "w", newline="") as fh: w = csv.DictWriter(fh, list(R[0]), lineterminator="\n"); w.writeheader(); w.writerows(R)
    os.replace(tmp, p); return p.name, time.time() - t


if __name__ == "__main__":
    from multiprocessing import get_context
    OUT.mkdir(exist_ok=True); os.nice(10); npr, lo, hi = map(int, sys.argv[1:4]); arms = sys.argv[4].split(","); SC = {"main": N.MAIN, "other": N.REST}[sys.argv[5]]; assert set(arms) <= set(N.ARMS); J = [(n, a, b, b + BLK) for b in range(lo, hi, BLK) for a in arms for n in SC]; t0 = time.time(); tot = 0.
    print(time.strftime("%F %T"), "blocks", len(J), flush=True)
    with get_context("spawn").Pool(npr) as P:
        for i, (name, sec) in enumerate(P.imap_unordered(block, J, chunksize=1)):
            tot += sec; g = guard()
            if i % 50 == 49: print(time.strftime("%T"), i + 1, "/", len(J), f"cpu-h {tot / 3600:.2f}", flush=True)
            if g: print("STOPPED", g, flush=True); P.terminate(); sys.exit(2)
    print(time.strftime("%F %T"), "complete", f"cpu-h {tot / 3600:.2f}, {(time.time() - t0) / 60:.1f} min", flush=True)
