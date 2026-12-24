#!/usr/bin/env python3
"""Tables of the paper from the result files (design_fix_20261220/FORMAL_*.csv, written by ana_*.py). Each table is written
as tab_<name>.tex; a table whose source file is missing is skipped with a message."""
import csv, math, sys
from pathlib import Path
H = Path(__file__).resolve().parent; DF = H.parents[1] / "design_fix_20261220"
NAME = {"CB12-S12": "$4\\times4$ grid, limit 30\\%", "CANCER": "Cancer", "CB12-S4": "$4\\times4$ grid, limit 35\\%", "OSA-severe": "Sleep apnea, severe", "OSA-mild": "Sleep apnea, mild to moderate"}
FIVE = list(NAME); DES = ["cKG", "cEI", "tMSE", "entropy", "Comb-BOIN12"]; DLAB = {"entropy": "Entropy reduction", "cKG": "cKG", "cEI": "cEI", "tMSE": "tMSE", "Comb-BOIN12": "Comb-BOIN12", "greedyM": "Greedy (first term)", "thompson": "Thompson sampling"}
def rd(f): p = DF / f; return list(csv.DictReader(open(p))) if p.exists() else None
def f1(x): return f"{float(x):.1f}"
def sgn(x): x = float(x); return f"${'-' if x < 0 else '+'}${abs(x):.1f}" if abs(x) >= .05 else "0.0"
def rng(v): v = [float(x) for x in v]; return f"{min(v):.1f}" if f"{min(v):.1f}" == f"{max(v):.1f}" else f"{min(v):.1f} to {max(v):.1f}"
def p5k():                                                                   # FORMAL_REP5K.csv: replicates 0-4999, 60 participants, five surfaces
    R = rd("FORMAL_REP5K.csv"); return None if R is None else {(r["setting"], r["versus"]): r for r in R}
def lev5(P, n, d, k):                                                       # (mean, SE) of design d at 5,000 trials; d = "cKG" or a comparator
    r = P[(n, "cEI")] if d == "cKG" else P[(n, d)]; w = "ckg" if d == "cKG" else "other"; return float(r[f"{w}_{k}_5k"]), float(r[f"{w}_{k}_se_5k"])
def write(name, body): open(H / f"tab_{name}.tex", "w").write(body); print("wrote", name)

def table1():
    R = rd("FORMAL_TABLE1.csv"); A = rd("FORMAL_APPD.csv"); J = rd("FORMAL_MJ2.csv"); O = rd("FORMAL_OTHER.csv"); P = p5k()
    if None in (R, A, J, O, P): return print("skip table1")
    T = {(r["setting"], r["design"]): r for r in R}; C = {r["setting"]: r for r in A}; MJ = {r["setting"]: r for r in J}; OT = {(r["setting"], r["measure"]): r for r in O}
    K = ("correct", "best", "toxic", "above"); L = []
    for n in FIVE:
        assert all(abs(float(C[n]["ckg_" + k]) - float(T[(n, "cKG")][k])) < 0.06 for k in K)        # same cKG trials as Table S
        L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{NAME[n]}}}\\\\")
        for d, lab in (("cKG", "cKG"), ("CB12-c", "Comb-BOIN12, continuous efficacy"), ("Comb-BOIN12", "Comb-BOIN12, binary response")):
            L.append(f"\\quad {lab} & " + " & ".join(f1(lev5(P, n, d, k)[0]) for k in K) + "\\\\")
        L.append("\\quad Mozgunov and Jaki & " + " & ".join(f1(MJ[n][k]) for k in K) + "\\\\")
    sd = lambda ks: rng([lev5(P, n, d, k)[1] for n in FIVE for k in ks for d in ("cKG", "Comb-BOIN12", "CB12-c")])
    sdj = lambda ks: rng([MJ[n][k + "_se"] for n in FIVE for k in ks])
    nn = [float(MJ[n]["none"]) for n in FIVE]
    write("main", r"""\begin{table}[!tp]
\centering
\small
\caption{cKG, two published designs and an adaptation of Comb-BOIN12 to continuous efficacy, with 60 participants, all in cohorts of two.}
\label{tab:main}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & Correct & Participants & Toxic & Participants at\\
 & selection (\%) & at the target & selection (\%) & pairs above limit\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} Means over 5,000 simulated trials per design and scenario; Mozgunov and Jaki, 1,000. Correct and toxic selection: percentage of trials recommending the target and a pair above the limit. Participants: mean number receiving the target and a pair above the limit, of at most 60. cKG: score~\eqref{eq:score} with $H=100$ and $M$ at its default, cohorts of two. Every design uses cohorts of two and its own model and rules. Comb-BOIN12, continuous efficacy: our adaptation, which uses the same efficacy outcome as cKG (Appendix~\ref{sec:app_cb12c}); binary response: the published design, with responders defined by the thresholds of Section~\ref{sec:sim}. Both use the contour for the final recommendation; under the rule stated in its article, Table~\ref{tab:cbrule}. Mozgunov and Jaki: published code and settings; it ended without a recommendation in """ + f"{min(nn):.1f}\\% to {max(nn):.1f}\\%" + r""" of trials. Both published designs and cKG in cohorts of three: Table~\ref{tab:other}. Monte Carlo SEs: selection """ + sd(("correct", "toxic")) + ", participants " + sd(("best", "above")) + "; Mozgunov and Jaki, " + sdj(("correct", "toxic")) + " and " + sdj(("best", "above")) + r"""; differences with SEs, paired by trial except for Mozgunov and Jaki: Table~\ref{tab:pairs}.
\end{minipage}
\end{table}
""")

def scores():
    R = rd("FORMAL_TABLE1.csv"); Mo = rd("FORMAL_MORE.csv"); P = p5k()
    if None in (R, Mo, P): return print("skip scores")
    T = {(r["setting"], r["design"]): r for r in R}; T.update({(r["setting"], r["design"]): r for r in Mo if int(r["N"]) == 60})
    S6 = ["cKG", "cEI", "thompson", "tMSE", "entropy", "greedyM"]; assert all(int(T[(n, d)]["trials"]) == 1000 for n in FIVE for d in S6)
    L = []
    for n in FIVE:
        L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{NAME[n]}}}\\\\")
        for d in S6:
            v = [float(T[(n, d)][k]) if d == "greedyM" else lev5(P, n, d, k)[0] for k in ("correct", "best", "toxic", "above")]
            L.append(f"\\quad {DLAB[d]} & " + " & ".join(f1(x) for x in v) + "\\\\")
    se = {k: rng([lev5(P, n, d, k)[1] for n in FIVE for d in S6 if d != "greedyM"]) for k in ("correct", "best", "toxic", "above")}
    seg = {k: rng([T[(n, "greedyM")][k + "_se"] for n in FIVE]) for k in ("correct", "best", "toxic", "above")}
    write("scores", r"""\begin{table}[t]
\centering
\small
\caption{Selection and allocation with 60 participants under the same safety rules: cKG, the four published scores and greedy allocation, the first term of the cKG score alone.}
\label{tab:scores}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & Correct & Participants & Toxic & Participants\\
 & selection (\%) & at the target & selection (\%) & above the limit\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} Means over 5,000 simulated trials per design and scenario; greedy allocation, 1,000. Correct and toxic selection: percentage of trials recommending the target and a pair above the limit. Participants: mean number receiving the target and a pair above the limit, of 60. cKG: score~\eqref{eq:score} with $H=100$ and $M$ at its default. Monte Carlo SEs: correct selection """ + se["correct"] + ", participants at the target " + se["best"] + ", toxic selection " + se["toxic"] + ", participants above the limit " + se["above"] + "; greedy allocation, " + seg["correct"] + ", " + seg["best"] + ", " + seg["toxic"] + " and " + seg["above"] + r""". Differences and their SEs, paired by trial: Table~\ref{tab:pairs}.
\end{minipage}
\end{table}
""")

def pairs():
    R = rd("FORMAL_PAIRS.csv"); Q = rd("FORMAL_PAIRED.csv"); Dm = rd("FORMAL_MORE_DIFF.csv"); J = rd("FORMAL_MJ2.csv"); T = rd("FORMAL_TABLE1.csv")
    P = p5k()
    if None in (R, Q, J, T, Dm, P): return print("skip pairs")
    K = ("correct", "best", "toxic", "above"); MJ = {r["setting"]: r for r in J}; TT = {(r["setting"], r["design"]): r for r in T}; L = []
    cell = lambda d, s: f"{sgn(d)} ({float(s):.1f})" if float(s) >= .05 else f"{sgn(d)} ($<$0.1)"
    for n in FIVE:
        L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{NAME[n]}}}\\\\")
        for v in ("cEI", "thompson", "tMSE", "entropy", "greedyM"):
            if v == "greedyM":
                r = [x for x in Dm if x["setting"] == n and x["versus"] == v and int(x["N"]) == 60][0]
                L.append(f"\\quad cKG $-$ {DLAB[v]}$^\\ast$ & " + " & ".join(cell(r["d_" + k], r["se_" + k]) for k in K) + "\\\\")
            else:
                r = P[(n, v)]; L.append(f"\\quad cKG $-$ {DLAB[v]} & " + " & ".join(cell(r[f"d_{k}_5k"], r[f"se_{k}_5k"]) for k in K) + "\\\\")
        for v, lab in (("CB12-c", "Comb-BOIN12, continuous efficacy"), ("Comb-BOIN12", "Comb-BOIN12, binary response")):
            r = P[(n, v)]; L.append(f"\\quad cKG $-$ {lab} & " + " & ".join(cell(r[f"d_{k}_5k"], r[f"se_{k}_5k"]) for k in K) + "\\\\")
        m = MJ[n]
        L.append("\\quad cKG $-$ Mozgunov and Jaki & " + " & ".join(cell(lev5(P, n, "cKG", k)[0] - float(m[k]), (lev5(P, n, "cKG", k)[1] ** 2 + float(m[k + "_se"]) ** 2) ** .5) for k in K) + "\\\\")
    write("pairs", r"""\begin{table}[t]
\centering
\scriptsize
\caption{Differences between cKG and each other design with 60 participants, with Monte Carlo SEs.}
\label{tab:pairs}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & Correct & Participants & Toxic & Participants\\
 & selection (\%) & at the target & selection (\%) & above the limit\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} 5,000 trials per design and scenario, all in cohorts of two; $^\ast$greedy allocation, the first 1,000. Under every design except that of Mozgunov and Jaki, participant $k$ of trial $r$ has the same random efficacy deviation and DLT variable, so these differences are paired by trial; the code of Mozgunov and Jaki simulates its own outcomes (1,000 trials), and its differences are unpaired.
\end{minipage}
\end{table}
""")

def rule():
    R = rd("FORMAL_RULE.csv")
    if R is None: return print("skip rule")
    T = {(r["setting"], r["score"]): r for r in R}; L = []
    for d in DES[:4]:
        for k, lab in (("correct", "correct selection (\\%)"), ("best", "participants at the target"), ("toxic", "toxic selection (\\%)"), ("above", "participants above the limit")):
            L.append(f"{DLAB[d]}, {lab} & " + " & ".join(f"{sgn(T[(n, d)]['d_' + k])} ({float(T[(n, d)]['se_' + k]):.1f})" for n in FIVE) + "\\\\")
        if d != DES[3]: L.append("\\addlinespace[2pt]")
    write("rule", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.6pt}
\caption{What the three decisions add: each score under the three decisions minus the same score with one cutoff, paired by trial.}
\label{tab:rule}
\begin{tabular}{@{}lccccc@{}}
\toprule
 & Grid, limit 30\% & Cancer & Grid, limit 35\% & \multicolumn{2}{c}{Sleep apnea}\\
\cmidrule(l){5-6}
 & & & & Severe & Mild to moderate\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} Mean paired difference over 1,000 trials (SE); correct and toxic selection in percentage points. One cutoff: a pair is treated and recommended while $P(d)\ge\tau_0$, no pair is eliminated, the rule after a DLT closes untested pairs only, and every trial ends with a recommendation.
\end{minipage}
\end{table}
""")

def hcurve():
    R = rd("FORMAL_H.csv")
    if R is None: return print("skip h")
    T = {(r["setting"], r["H"]): r for r in R}; HS = ["0", "30", "100", "300", "1000", "inf"]; L = []
    for n in FIVE:
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{{NAME[n]}}}\\\\")
        for k, lab in (("correct", "Correct selection (\\%)"), ("best", "Participants at the target"), ("toxic", "Toxic selection (\\%)"), ("above", "Participants above the limit")):
            L.append(f"\\quad {lab} & " + " & ".join(f1(T[(n, h)][k]) for h in HS) + "\\\\")
    write("h", r"""\begin{table}[t]
\centering
\scriptsize
\caption{cKG against $H$, the number of patients after the trial (Figure~\ref{fig:h}).}
\label{tab:h}
\begin{tabular}{@{}lcccccc@{}}
\toprule
$H$ & 0 & 30 & 100 & 300 & 1,000 & $\infty$\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} 1,000 trials per value, the same random outcomes for every $H$. Monte Carlo SEs: correct selection """ + rng([T[(n, h)]["correct_se"] for n in FIVE for h in HS]) + ", participants at the target " + rng([T[(n, h)]["best_se"] for n in FIVE for h in HS]) + ", toxic selection " + rng([T[(n, h)]["toxic_se"] for n in FIVE for h in HS]) + ", participants above the limit " + rng([T[(n, h)]["above_se"] for n in FIVE for h in HS]) + r""".
\end{minipage}
\end{table}
""")

def mech():
    R = rd("FORMAL_MECH.csv"); Mo = rd("FORMAL_MORE_MECH.csv"); Q = rd("FORMAL_REACH.csv")
    if None in (R, Mo, Q): return print("skip mech")
    T = {(r["setting"], r["design"]): dict(r) for r in R + Mo}; f0 = lambda v: f"{float(v):.0f}"
    for r in Q: T[(r["setting"], r["score"].replace("cKG-onlineNB-H100", "cKG"))].update(r)
    S6 = ["cKG", "cEI", "thompson", "tMSE", "entropy", "greedyM"]; L = []
    for key, lab, fmt in (("share_current_pick", "Share of cohorts assigned to the current recommendation (\\%)", f0),
                          ("participants_at_pick", "Participants at the pair finally recommended", f1), ("reach", "Trials that treated the target (\\%)", f0),
                          ("choose_if_reached", "Trials that recommended the target, among those that treated it (\\%)", f0),
                          ("at_target_if_reached", "Participants at the target, in trials that treated it", f1)):
        L.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textit{{{lab}}}}}\\\\")
        for n in FIVE: L.append(f"\\quad {NAME[n]} & " + " & ".join(fmt(T[(n, d)][key]) if T[(n, d)][key] != "nan" else "--" for d in S6) + "\\\\")
    write("mech", r"""\begin{table}[t]
\centering
\small
\caption{Allocation by score: share of cohorts after the starting cohorts, among those assigned when some pair would be recommended, that received that pair, and mean participants at the pair finally recommended (trials with a recommendation), over 1,000 trials of 60 participants per design and scenario; and how often the target was treated and then recommended, over 5,000 trials (greedy allocation, 1,000).}
\label{tab:mech}
\begin{tabular}{@{}lcccccc@{}}
\toprule
 & cKG & cEI & Thompson & tMSE & Entropy & Greedy\\
 & & & sampling & & reduction & (first term)\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

HELD = ["CB12-S1", "CB12-S2", "CB12-S3", "CB12-S5", "CB12-S6", "CB12-S7", "CB12-S8", "CB12-S9", "CB12-S10", "CB12-S11", "CB12-S13", "CB12-S14", "CB12-S15", "CB12-S16", "CB12-S17", "CB12-S18", "CB12-S19"]
def sname(n): return NAME[n] if n in NAME else "Scenario " + n.split("-S")[1]
def appc():
    R = rd("FORMAL_APPC.csv")
    if R is None: return print("skip appc")
    R += rd("FORMAL_APPC_MORE.csv") or []   # greedy and Thompson sampling, ana_more_held.py
    T = {(r["setting"], r["design"]): r for r in R}
    DES = ["cKG", "cEI", "thompson", "tMSE", "entropy", "greedyM", "Comb-BOIN12"]
    if not all((n, d) in T and int(T[(n, d)]["trials"]) == 1000 for n in HELD for d in DES): return print("skip appc: incomplete")
    def blk(keys, cap, lab, note):
        L = []
        for n in HELD:
            cells = []
            for k in keys:
                kk = "none" if (n == "CB12-S9" and k == "correct") else k
                cells += [f1(T[(n, d)][kk]) for d in DES]
            L.append(f"{sname(n)}{'$^a$' if n == 'CB12-S9' else ''} & " + " & ".join(cells) + "\\\\")
        h1, h2 = keys
        return (r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\caption{""" + cap + r"""}
\label{""" + lab + r"""}
\begin{tabular}{@{}lcccccccccccccc@{}}
\toprule
 & \multicolumn{7}{c}{""" + {"correct": "Correct selection (\\%)", "toxic": "Toxic selection (\\%)", "best": "Participants at the target", "above": "Participants above the limit"}[h1] + r"""} & \multicolumn{7}{c}{""" + {"correct": "Correct selection (\\%)", "toxic": "Toxic selection (\\%)", "best": "Participants at the target", "above": "Participants above the limit"}[h2] + r"""}\\
\cmidrule(lr){2-8}\cmidrule(l){9-15}
 & cKG & cEI & TS & tMSE & Entr. & Gr. & CB12 & cKG & cEI & TS & tMSE & Entr. & Gr. & CB12\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} """ + note + r"""
\end{minipage}
\end{table}
""")
    se = lambda k: rng([T[(n, d)][("none" if (n == "CB12-S9" and k == "correct") else k) + "_se"] for n in HELD for d in DES])
    n1 = (r"1,000 trials per design and scenario, 60 participants, cKG with $H=100$ and $M$ at a response rate of 20\%. TS, Thompson sampling; Gr., greedy allocation (first term of the cKG score); Entr., entropy reduction; CB12, Comb-BOIN12 with its binary response and the contour. "
          r"$^a$No pair is acceptable; the entry under correct selection is the percentage of trials ending without a recommendation. Monte Carlo SEs: correct selection " + se("correct") + ", toxic selection " + se("toxic") + ".")
    n2 = "Same trials as Table~\\ref{tab:appc1}. Monte Carlo SEs: participants at the target " + se("best") + ", above the limit " + se("above") + "."
    write("appc", blk(("correct", "toxic"), "Correct and toxic selection in the other 17 Comb-BOIN12 scenarios.", "tab:appc1", n1) + "\n" +
                  blk(("best", "above"), "Participants at the target and above the limit in the other 17 Comb-BOIN12 scenarios.", "tab:appc2", n2))

def appd():
    R = rd("FORMAL_APPD.csv")
    if R is None: return print("skip appd")
    T = {r["setting"]: r for r in R}; order = FIVE + HELD
    if not all(n in T for n in order): return print("skip appd: incomplete")
    L = []
    for n in order:
        r = T[n]; c = "none" if n == "CB12-S9" else "correct"
        L.append(f"{sname(n)}{'$^a$' if n == 'CB12-S9' else ''} & {f1(r['ckg_' + c])} & {f1(r['cc_' + c])} & {sgn(r['d_' + c])} ({float(r['se_' + c]):.1f}) & {f1(r['ckg_best'])} & {f1(r['cc_best'])} & {f1(r['ckg_toxic'])} & {f1(r['cc_toxic'])} & {sgn(r['d_toxic'])} ({float(r['se_toxic']):.1f})\\\\")
        if n == FIVE[-1]: L.append("\\addlinespace")
    write("appd", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3pt}
\caption{cKG and Comb-BOIN12 with continuous efficacy.}
\label{tab:appd}
\begin{tabular}{@{}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{Correct selection (\%)} & \multicolumn{2}{c}{Participants at the target} & \multicolumn{3}{c}{Toxic selection (\%)}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-9}
 & cKG & CB12-c & Difference & cKG & CB12-c & cKG & CB12-c & Difference\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} CB12-c: Comb-BOIN12 with the efficacy outcome in place of its binary response (Appendix~\ref{sec:app_cb12c}), the continuous-efficacy version of Table~\ref{tab:main}, with the contour. 1,000 trials per design and scenario; differences, cKG minus CB12-c, with SEs paired by trial; Table~\ref{tab:pairs} reports the differences over 5,000 trials on the five main surfaces. $^a$No pair is acceptable; the entries under correct selection are the percentages of trials ending without a recommendation.
\end{minipage}
\end{table}
""")

def mtab():
    R = rd("FORMAL_MCURVE.csv")
    if R is None: return print("skip m")
    L = []
    for n in FIVE:
        P = sorted([r for r in R if r["setting"] == n], key=lambda r: float(r["k"]))
        L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{NAME[n]}}}\\\\")
        for r in P:
            k = float(r["k"]); L.append(f"\\quad ${'+' if k > 0 else ('-' if k < 0 else '')}{abs(k):g}$ & {f1(r['correct'])} & {f1(r['best'])} & {f1(r['toxic'])} & {f1(r['above'])}\\\\")
    write("m", r"""\begin{table}[t]
\centering
\scriptsize
\caption{cKG as $M$ moves from two outcome SDs below its default to two above (Figure~\ref{fig:m}).}
\label{tab:m}
\begin{tabular}{@{}lcccc@{}}
\toprule
$M$, SDs from default & Correct & Participants & Toxic & Participants\\
 & selection (\%) & at the target & selection (\%) & above the limit\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} Default $M$: 0 (no change from baseline) in sleep apnea and cancer; a response rate of 20\% on the two $4\times4$ grids. Outcome SDs: 7.7 events per hour, 28.3 percentage points and 1. 1,000 trials per value, the same random outcomes for every value. Monte Carlo SEs: correct selection """ + rng([r["correct_se"] for r in R]) + ", toxic selection " + rng([r["toxic_se"] for r in R]) + r""".
\end{minipage}
\end{table}
""")

def extra():
    R = rd("FORMAL_EXTRA.csv"); Mo = rd("FORMAL_MORE_EXTRA.csv")      # ana_extra.py and ana_more.py: stored formal records
    if R is None or Mo is None: return print("skip extra")
    T = {(r["setting"], r["design"]): r for r in R + Mo}; D7 = ["cKG", "cEI", "thompson", "tMSE", "entropy", "greedyM", "Comb-BOIN12"]; L = []
    for key, lab in (("loss_acc", "Efficacy shortfall of the recommended pair"), ("dlt", "DLTs per trial")):
        L.append(f"\\multicolumn{{8}}{{@{{}}l}}{{\\textit{{{lab}}}}}\\\\")
        for n in FIVE: L.append(f"\\quad {NAME[n]} & " + " & ".join(f1(T[(n, d)][key]) for d in D7) + "\\\\")
    se = lambda k: rng([T[(n, d)][k] for n in FIVE for d in D7])
    write("extra", r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\caption{Efficacy shortfall of the recommended pair and DLTs per trial.}
\label{tab:extra}
\begin{tabular}{@{}lccccccc@{}}
\toprule
 & cKG & cEI & Thompson & tMSE & Entropy & Greedy & Comb-\\
 & & & sampling & & reduction & (first term) & BOIN12\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} Shortfall: efficacy of the target minus that of the recommended pair, over trials that recommended an acceptable pair; response-rate percentage points on the grids, percentage points of tumor change in cancer and events per hour in sleep apnea. The first 1,000 trials of each design and scenario in Tables~\ref{tab:scores} and~\ref{tab:main}, each of 60 participants. Monte Carlo SEs: shortfall """ + se("loss_acc_se") + ", DLTs " + se("dlt_se") + r""".
\end{minipage}
\end{table}
""")

def value():
    R = rd("FORMAL_VALUE.csv")                          # ana_value_paper.py: stored trials valued at the true surfaces
    if R is None: return print("skip value")
    T = {(r["setting"], r["design"]): r for r in R}; S6 = ["cKG", "cEI", "thompson", "tMSE", "entropy", "greedyM"]; S4 = S6[1:5]; CB = ["CB12-c", "CB12"]; ALL = S6 + CB; L = []
    assert all(int(T[(n, d)]["trials"]) == (1000 if d == "greedyM" else 5000) for n in FIVE for d in ALL)
    num = lambda x: (f"$-${abs(float(x)):.1f}" if float(x) <= -.05 else f"{abs(float(x)):.1f}")
    for k, lab in (("part", "The 60 participants"), ("later", "Later patients, at the recommended pair"), ("total", "Total: participants and 100 later patients")):
        L.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\textit{{{lab}}}}}\\\\")
        for n in FIVE:
            L.append(f"\\quad {NAME[n]} & " + " & ".join(num(T[(n, d)][k]) + ("$^\\dagger$" if d != "cKG" and T[(n, d)]["flag_" + k] == "0" else "") for d in ALL) + "\\\\")
    for n in FIVE:                                       # the last block is the weighted mean of the first two
        assert all(abs((60 * float(T[(n, d)]["part"]) + 100 * float(T[(n, d)]["later"])) / 160 - float(T[(n, d)]["total"])) < 1e-4 for d in ALL), n
    se = lambda k, D: rng([T[(n, d)]["dse_" + k] for n in FIVE for d in D])
    frac = lambda D: max(max(int(T[(n, d)]["stopped_early"]), int(T[(n, d)]["no_recommendation"])) / int(T[(n, d)]["trials"]) for n in FIVE for d in D)
    assert frac(S6) <= .005 and f"{100 * frac(CB):.1f}" == "2.9", (frac(S6), frac(CB))
    k1 = ", ".join(f1(T[(n, "cKG-1k")]["total"]) for n in FIVE[:-1]) + " and " + f1(T[(FIVE[-1], "cKG-1k")]["total"])
    write("value", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Total gain under each score and under Comb-BOIN12: the mean gain above $M$ per person, as a percentage of the gain above $M$ at the target.}
\label{tab:value}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & cKG & cEI & Thompson & tMSE & Entropy & Greedy & \multicolumn{2}{c}{Comb-BOIN12}\\
\cmidrule(l){8-9}
 & & & sampling & & reduction & (first term) & Continuous & Binary\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} A person who receives pair $d$ gains $e(d)$ if $d$ is acceptable and $M$ otherwise (Section~\ref{sec:methods}), evaluated at the true surfaces. Entries are the mean gain above $M$ per person as a percentage of $e(d^*)-M$, the gain above $M$ at the target: 100 is every person at the target and 0 every person at $M$. Later patients receive the recommended pair; the total weights the first block by 60 and the second by 100. A participant not enrolled after an early stop and the later patients of a trial without a recommendation count as $M$ (at most 0.5\% of trials under the scores and 2.9\% under Comb-BOIN12). Entries are negative where the assigned pairs have mean efficacy below $M$, as four of the six acceptable pairs in cancer have (mean tumor growth). The six scores run under the same safety rules; Comb-BOIN12 is a complete design with its own model and rules, run with continuous efficacy or with its binary response, with the contour for the final recommendation (Table~\ref{tab:main}). Every design has the same random outcomes; 60 participants; 5,000 trials per design and scenario. Greedy allocation has 1,000 trials and is compared with cKG in the same 1,000, where the totals of cKG are """ + k1 + r""". $^\dagger$Within two SEs of cKG, paired by trial. SEs of the differences from cKG: participants """ + se("part", S4 + CB) + ", later patients " + se("later", S4 + CB) + ", total " + se("total", S4 + CB) + "; greedy allocation, " + se("part", ["greedyM"]) + ", " + se("later", ["greedyM"]) + " and " + se("total", ["greedyM"]) + r""".
\end{minipage}
\end{table}
""")

def cbrule():
    R = rd("FORMAL_CB12RULE.csv")                       # ana_cb12_rule.py: the same Comb-BOIN12 trials under the contour and under the rule stated in the article
    if R is None: return print("skip cbrule")
    P = p5k(); T = {(r["setting"], r["version"], r["rule"]): r for r in R if r["cohort"] == "2"}; L = []; V = [(v, u) for v in ("continuous", "binary") for u in ("contour", "rectangle")]
    for n in FIVE:                                        # the contour columns are the entries of Table 1
        for v, d in (("binary", "Comb-BOIN12"), ("continuous", "CB12-c")): assert all(abs(float(T[(n, v, "contour")][k]) - lev5(P, n, d, k)[0]) < 1e-4 for k in ("correct", "best", "toxic", "above")), n
    for k, lab in (("correct", "Correct selection (\\%)"), ("toxic", "Toxic selection (\\%)")):
        L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{lab}}}}}\\\\")
        for n in FIVE: L.append(f"\\quad {NAME[n]} & " + " & ".join([f1(lev5(P, n, "cKG", k)[0])] + [f1(T[(n, v, u)][k]) for v, u in V]) + "\\\\")
    se = lambda k, c: rng([T[(n, v, u)][c + k + ("_se" if c == "" else "")] for n in FIVE for v, u in V])
    write("cbrule", r"""\begin{table}[t]
\centering
\scriptsize
\caption{Comb-BOIN12 under two final rules: the estimated maximum tolerated contour, used in this paper, and the narrower rule stated in its article.}
\label{tab:cbrule}
\begin{tabular}{@{}lccccc@{}}
\toprule
 & & \multicolumn{2}{c}{Continuous efficacy} & \multicolumn{2}{c}{Binary response}\\
\cmidrule(lr){3-4}\cmidrule(l){5-6}
 & cKG & Contour & Stated & Contour & Stated\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} 5,000 trials of 60 participants per design and scenario, in cohorts of two. The final rule changes only the recommendation, so the numbers of participants are those of Table~\ref{tab:main} under both rules. Stated: the recommended pair may not exceed the estimated maximum tolerated pair in either drug. Monte Carlo SEs of the differences from cKG, paired by trial: correct selection """ + se("correct", "dse_") + ", toxic selection " + se("toxic", "dse_") + r""" points.
\end{minipage}
\end{table}
""")

def other():
    R = rd("FORMAL_OTHER.csv"); C3 = rd("FORMAL_COH3.csv")    # ana_other.py (Mozgunov-Jaki, Comb-BOIN12 in cohorts of three); ana_rep5k_coh3.py B (cKG in cohorts of three)
    if R is None or C3 is None: return print("skip other")
    T = {(r["setting"], r["measure"]): r for r in R}; C = {r["setting"]: r for r in C3}; K = ("correct", "best", "toxic", "above"); L = []
    for n in FIVE:
        assert all(abs(float(C[n][f"cb12m3_{k}"]) - float(T[(n, k)]["CB12m3"])) < 0.01 and abs(float(C[n][f"mj3_{k}"]) - float(T[(n, k)]["MJ"])) < 0.01 for k in K), n
        L.append(f"\\multicolumn{{5}}{{@{{}}l}}{{{NAME[n]}}}\\\\")
        L.append("\\quad cKG-3 & " + " & ".join(f1(C[n][f"ckg3_{k}"]) for k in K) + "\\\\")
        L.append("\\quad CB12-3 & " + " & ".join(f1(T[(n, k)]["CB12m3"]) for k in K) + "\\\\")
        L.append("\\quad MJ-3 & " + " & ".join(f1(T[(n, k)]["MJ"]) for k in K) + "\\\\")
        for lab, d in (("CB12-3", "cb12m3"), ("MJ-3", "mj3")):
            L.append(f"\\quad cKG-3 $-$ {lab} & " + " & ".join(f"{sgn(C[n][f'd_{d}_{k}'])} ({float(C[n][f'se_{d}_{k}']):.1f})" for k in K) + "\\\\")
    se = lambda ks: rng([x for n in FIVE for k in ks for x in (C[n][f"ckg3_{k}_se"], T[(n, k)]["CB12m3_se"], T[(n, k)]["MJ_se"])])
    nn = [float(T[(n, "none")]["MJ"]) for n in FIVE]
    det = lambda n, k: abs(float(C[n][f"d_ckg2_{k}"])) > 2 * float(C[n][f"se_ckg2_{k}"])
    assert all(float(C[n][f"d_ckg2_{k}"]) < 0 for n in FIVE for k in ("correct", "best", "above") if det(n, k))
    lo = {k: [n for n in FIVE if not det(n, k)] for k in ("correct", "best", "above")}
    assert lo["correct"] == ["CB12-S4", "OSA-severe", "OSA-mild"] and lo["best"] == ["OSA-mild"] and lo["above"] == ["OSA-severe"], lo
    mag = lambda k, ns: rng([-float(C[n][f"d_ckg2_{k}"]) for n in ns])
    d2s = ("cKG-3 selected the target less often on the grid with a 30\\% limit and in cancer, by " + mag("correct", ["CB12-S12", "CANCER"]).replace(" to ", " and ")
           + " points, and as often elsewhere; it treated fewer participants at the target, by " + mag("best", [n for n in FIVE if n != "OSA-mild"]) + " participants"
           + ", except in mild to moderate sleep apnea (level), and fewer above the limit, by " + mag("above", [n for n in FIVE if n != "OSA-severe"]) + " participants, except in severe sleep apnea (level)")
    write("other", r"""\begin{table}[t]
\centering
\scriptsize
\caption{cKG and the two published designs in cohorts of three, the published size of these designs: cKG-3, Comb-BOIN12 (CB12-3) and Mozgunov and Jaki (MJ-3).}
\label{tab:other}
\begin{tabular}{@{}lcccc@{}}
\toprule
 & Correct & Participants & Toxic & Participants\\
 & selection (\%) & at the target & selection (\%) & above the limit\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} 1,000 trials per design and scenario, each of at most 60 participants in cohorts of three; in cohorts of two, Table~\ref{tab:main}. cKG-3: cutoffs calibrated to the 3+3 design in place of 2+4, $\tau_0$ unchanged and $\tau_1$ the own-data probability of acceptability after one DLT among three participants minus 0.001, 0.469 at a 30\% limit and 0.535 at 35\%; $\mathrm{KG}(d)$ looks ahead over one cohort of three and has weight $L+H/3$ in~\eqref{eq:score}, with $L$ the cohorts of three still to enroll; in sleep apnea it starts with one cohort of three at the lowest dose of each drug alone. Differences with cKG-3 are paired by trial for CB12-3 and unpaired for MJ-3; SEs in parentheses. Against cKG in cohorts of two (paired), """ + d2s + r""". CB12-3: binary response and the contour; under the rule stated in its article, Appendix~\ref{sec:app_cb12c}. Against its first 1,000 trials in cohorts of two, Comb-BOIN12 in cohorts of three selected the target as often except on the grid with a 35\% limit (5.3 points more often; SE 2.1, computed without pairing), and selected a pair above the limit more often in every scenario, by 2.0 to 11.7 points: one DLT among three participants, 33\%, is below its de-escalation boundary of 36\% at a 30\% limit, whereas one among two, 50\%, is above it. MJ-3 ended without a recommendation in """ + f"{min(nn):.1f}\\% to {max(nn):.1f}\\%" + r""" of trials, most in cancer. Monte Carlo SEs of the levels: selection """ + se(("correct", "toxic")) + ", participants " + se(("best", "above")) + r""".
\end{minipage}
\end{table}
""")

def review():
    A, B = rd("REVIEW2_A.csv"), rd("REVIEW2_B.csv")          # ana_review2.py (run_review2.py)
    if A is None or B is None: return print("skip review")
    a = {(r["setting"], r["score"]): r for r in A}; b = {(r["setting"], r["score"]): r for r in B}; L = []
    for n in FIVE:
        L.append(r"\multicolumn{9}{@{}l}{" + NAME[n] + r"}\\")
        for d in ("cKG", "cEI", "tMSE", "entropy"):
            x, y = a[(n, d)], b[(n, d)]
            L.append(r"\quad " + DLAB[d] + " & " + " & ".join(f1(v) for v in (x["one_correct"], x["fix_correct"], x["correct"], y["correct"],
                                                                                  x["one_toxic"], x["fix_toxic"], x["toxic"], y["toxic"])) + r"\\")
    se = rng([r[k + "_se"] for r in A + B for k in ("correct", "toxic")])
    d1 = [float(r["d1_above"]) for r in A]; d3 = [-float(r["d_above"]) for r in A]; sg2 = lambda v: f"${v:+.2f}$"      # tau1 off minus one cutoff; three decisions minus tau1 off
    assert max(abs(v) for v in d1) < 0.225 and round(max(d3), 1) == 7.7 and round(max(-float(r["d_correct"]) for r in A), 1) == 15.1   # text of Section 4.2 and the abstract
    abv = (f" Mean number of participants above the limit: with $\\tau_1$ off, {sg2(min(d1))} to {sg2(max(d1))} against one cutoff; with the three decisions, "
           f"${min(d3):+.1f}$ to ${max(d3):+.1f}$ against $\\tau_1$ off.")
    write("review", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\caption{Where the effect of the safety rules comes from: one cutoff, the three decisions, the three decisions with a treated pair required to meet $\tau_0$, and the three decisions with at least six participants at the recommended pair.}
\label{tab:review}
\begin{tabular}{@{}lcccccccc@{}}
\toprule
 & \multicolumn{4}{c}{Correct selection (\%)} & \multicolumn{4}{c}{Toxic selection (\%)}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
 & One & Three & $\tau_1$ off & Six & One & Three & $\tau_1$ off & Six\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} One, one cutoff; Three, the three decisions (the first 1,000 trials of Table~\ref{tab:scores}); $\tau_1$ off, a treated pair needs $P(d)\ge\tau_0$, as an untested one; Six, the recommendation is restricted to pairs with at least six participants. 1,000 trials of 60 participants per cell, on the same random outcomes. Monte Carlo SEs """ + se + r""" points.""" + abv + r"""
\end{minipage}
\end{table}
""")

def corr():                                                                  # corr_20261222/FORMAL_CORR.csv and FORMAL_CORR_MECH.csv (ana_corr.py, ana_corr_mech.py)
    K_ = H.parents[1] / "corr_20261222"
    if not (K_ / "FORMAL_CORR.csv").exists() or not (K_ / "FORMAL_CORR_MECH.csv").exists(): return print("skip corr")
    R = list(csv.DictReader(open(K_ / "FORMAL_CORR.csv"))); T = {(r["setting"], r["measure"], r["rho"]): r for r in R}
    Mc = {(r["setting"], float(r["rho"])): r for r in csv.DictReader(open(K_ / "FORMAL_CORR_MECH.csv"))}; RH = ["-0.8", "-0.2", "0.2", "0.8"]; R5 = (-.8, -.2, 0., .2, .8); L = []
    cell = lambda r: f1(r["at_rho"]) + ("$^{\\ast}$" if r["beyond_2se"] == "1" else "")
    for n in FIVE:
        L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{{NAME[n]}}}\\\\")
        for k, lab in (("correct", "Correct selection (\\%)"), ("best", "Participants at the target"), ("toxic", "Toxic selection (\\%)"), ("above", "Participants above the limit")):
            a = [T[(n, k, r)] for r in RH]; assert len({x["at_rho0"] for x in a}) == 1 and all(x["trials"] == "1000" for x in a)
            L.append(f"\\quad {lab} & {cell(a[0])} & {cell(a[1])} & {f1(a[0]['at_rho0'])} & {cell(a[2])} & {cell(a[3])}\\\\")
        for k, lab in (("back", "with a DLT"), ("back0", "without a DLT")):
            L.append(f"\\quad Target treated again, first cohort {lab} (\\%) & " + " & ".join(f"{float(Mc[(n, r)][k]):.0f}" for r in R5) + "\\\\")
    se = lambda ks: rng([T[(n, k, r)]["se_diff"] for n in FIVE for k in ks for r in RH]); nn = lambda k: f"{min(int(r[k]) for r in Mc.values())} to {max(int(r[k]) for r in Mc.values())}"
    write("corr", r"""\begin{table}[t]
\centering
\scriptsize
\caption{cKG under a latent correlation $\rho$ between the efficacy and toxicity outcomes of a participant: the four measures of Table~\ref{tab:main} and how often the target was treated again after its first cohort.}
\label{tab:corr}
\begin{tabular}{@{}lccccc@{}}
\toprule
Latent correlation $\rho$ & $-0.8$ & $-0.2$ & 0 & 0.2 & 0.8\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} 1,000 trials of 60 participants per value. Each participant has a standard normal efficacy deviation $z_e$ and a latent DLT variable $\rho z_e+\sqrt{1-\rho^2}\,z_t$, with $z_t$ an independent standard normal variable, so both marginal distributions are those of $\rho=0$; at $\rho>0$, participants with a DLT have higher efficacy on average. The trials at each $\rho$ share $z_e$ and $z_t$ with those at $\rho=0$ (the first 1,000 trials of Table~\ref{tab:main}). $^{\ast}$Differs from $\rho=0$ by more than two paired SEs; paired SEs: correct selection """ + se(["correct"]) + ", participants at the target " + se(["best"]) + ", toxic selection " + se(["toxic"]) + ", participants above the limit " + se(["above"]) + r""". Target treated again: among the trials whose first cohort at the target had a DLT (""" + nn("n_first_dlt") + r""" trials) or had none (""" + nn("n_first_none") + r""" trials), the percentage in which the target received another cohort; binomial SEs """ + rng([r["back_se"] for r in Mc.values()]) + " and " + rng([r["back0_se"] for r in Mc.values()]) + r""".
\end{minipage}
\end{table}
""")


def example():                                                               # example_20261222 (trace_example.py): one stored trial replayed with the code of record
    X = H.parents[1] / "example_20261222"
    if not (X / "EXAMPLE_PATH.csv").exists(): return print("skip example")
    Pth = list(csv.DictReader(open(X / "EXAMPLE_PATH.csv"))); D = list(csv.DictReader(open(X / "EXAMPLE_DECISIONS.csv")))
    g = lambda x: f"{float(x):g}"; neg = lambda x, f: ("$-$" if float(x) < 0 else "") + format(abs(float(x)), f); mk = {"target": "$^{\\ast}$", "above limit": "$^{\\dagger}$", "acceptable": ""}; L = []
    for r in Pth:
        m = (float(r["efficacy_1"]) + float(r["efficacy_2"])) / 2
        post = f"{float(r['P_assigned']):.3f} & {float(r['own_P_assigned']):.3f} & {g(r['rec_aroxybutynin_mg'])} and {g(r['rec_atomoxetine_mg'])}" if r["recommended"] != "" else "-- & -- & --"
        L.append(f"{r['cohort']} & {g(r['aroxybutynin_mg'])} and {g(r['atomoxetine_mg'])}{mk[r['kind']]} & {r['dlts']} & {neg(m, '.1f')} & {post}\\\\")
    assert len(L) == 30
    write("expath", r"""\begin{table}[H]
\centering
\scriptsize\renewcommand{\arraystretch}{0.88}
\caption{One simulated trial of cKG in severe sleep apnea, cohort by cohort.}
\label{tab:expath}
\begin{tabular}{@{}clccccl@{}}
\toprule
 & Pair assigned & & Mean fall & \multicolumn{2}{c}{After the cohort, at this pair} & Recommendation\\
\cmidrule(lr){5-6}
Cohort & (mg) & DLTs & (events/h) & $P(d)$ & $\tilde P(d)$ & after the cohort (mg)\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} Pairs are aroxybutynin and atomoxetine; each cohort has two participants; the mean fall is that of the apnea--hypopnea index in the cohort. $^{\ast}$The target. $^{\dagger}$Above the limit. The first analysis follows the two starting cohorts. The recommendation is the pair that the design would recommend if the trial ended after the cohort.
\end{minipage}
\end{table}
""")
    c = min(int(r["cohort"]) for r in Pth if r["kind"] == "target"); A = sorted([d for d in D if int(d["for_cohort"]) == c], key=lambda d: -float(d["score"])); assert A[0]["chosen"] == "1" and len(A) >= 5
    L = [f"{g(d['aroxybutynin_mg'])} and {g(d['atomoxetine_mg'])} & {'Yes' if d['treated'] == '1' else 'No'} & {neg(d['mu'], '.2f')} & {float(d['P']):.3f} & {neg(d['first_term'], '.2f')} & {neg(d['KG'], '.3f')} & {neg(d['second_term'], '.2f')} & {neg(d['score'], '.2f')}\\\\" for d in A[:5]]
    write("exdec", r"""\begin{table}[H]
\centering
\scriptsize
\caption{The score at the decision for cohort """ + str(c) + r""" of the trial of Table~\ref{tab:expath}: the five admissible pairs of highest score.}
\label{tab:exdec}
\begin{tabular}{@{}lccccccc@{}}
\toprule
Pair (mg) & Treated & $\mu(d)$ & $P(d)$ & $\{\mu(d)-M\}P(d)$ & $\mathrm{KG}(d)$ & $(L+H/2)\,\mathrm{KG}(d)$ & $s(d)$\\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.92\linewidth}
\scriptsize\raggedright
\textit{Note.} $M=0$, $H=100$ and $L=""" + A[0]["cohorts_left_after"] + r"""$ cohorts to enroll after this one, so the weight of $\mathrm{KG}(d)$ is """ + g(A[0]["weight"]) + r"""; """ + str(len(A)) + r""" pairs were admissible. $\mu(d)$ and both terms are in events per hour; products and sums are computed from unrounded values.
\end{minipage}
\end{table}
""")


def truth():                                                                 # the two sleep apnea surfaces, from the settings
    sys.path.insert(0, str(DF)); import run_fix as RF; L = []; Phi = lambda h: .5 * (1 + math.erf(float(h) / 2 ** .5))
    X = {n: {tuple(q): (s["e"][k], 100 * Phi(s["h"][k]), s["above"][k], k == s["target"]) for k, q in enumerate(s["levels"])} for n, s in ((n, RF.SET[n][0]) for n in ("OSA-mild", "OSA-severe"))}
    def cell(v):
        if v is None: return "--"
        c = f"{v[0]:.1f} ({v[1]:.0f})"; return (f"\\textbf{{{c}}}" if v[3] else c) + ("$^\\ddagger$" if v[2] else "")
    for i, a in enumerate(("0", "2.5", "5", "7.5", "10")): L.append(f"{a} & " + " & ".join(cell(X[n].get((i, j))) for n in X for j in range(5)) + r" \\")
    write("truth", r"""\begin{table}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{3.4pt}
\caption{Sleep apnea surfaces of Willard et al., the values of Figure~1: mean reduction in the apnea--hypopnea index (events per hour) and, in parentheses, probability of a limiting event as we define it (\%).}
\label{tab:example_truth}
\begin{tabular}{@{}lrrrrrrrrrr@{}}
\toprule
 & \multicolumn{5}{c}{Mild to moderate disease} & \multicolumn{5}{c}{Severe disease} \\
\cmidrule(lr){2-6}\cmidrule(l){7-11}
Aroxybutynin & \multicolumn{5}{c}{Atomoxetine (mg)} & \multicolumn{5}{c}{Atomoxetine (mg)} \\
(mg) & 0 & 25 & 50 & 75 & 100 & 0 & 25 & 50 & 75 & 100 \\
\midrule
""" + "\n".join(L) + r"""
\bottomrule
\end{tabular}

\vspace{3pt}
\begin{minipage}{0.98\linewidth}
\scriptsize\raggedright
\textit{Note.} Bold: target. $^\ddagger$: above the limit of 30\%. The event is our dichotomization of their adverse-event burden, above 8.3 (mild to moderate) or 14.0 (severe).
\end{minipage}
\end{table}
""")


def opening():                                                               # exact values from the opening formula of Appendix A; no trial records
    from scipy.stats import norm; from scipy.integrate import quad; from scipy.optimize import brentq; L = []
    def E(f): return quad(lambda z: f(z) * norm.pdf(z), -12, 12, limit=400, epsabs=1e-13, epsrel=1e-11)[0]
    def sd(phi):                                                             # prior SD: mean and variance of a beta distribution with effective sample size one
        def gap(v): m = E(lambda z: norm.cdf(norm.ppf(phi) + v * z)); return E(lambda z: norm.cdf(norm.ppf(phi) + v * z) ** 2) - m * m - m * (1 - m) / 2
        return brentq(gap, .3, 5)
    def P(n, phi, v, r, x=0):                                                # x DLTs among n participants at the starting level
        w = lambda z: norm.sf(norm.ppf(phi) + v * z) ** (n - x) * norm.cdf(norm.ppf(phi) + v * z) ** x
        return E(lambda z: w(z) * norm.cdf(-r * z / math.sqrt(1 - r * r))) / E(w)
    dn = lambda x: f"{math.floor(x * 1000) / 1000:.3f}"
    for phi in (.3, .2, .1):
        v = sd(phi)
        for q in (5, 4, 3):
            u = 5 ** .5 * 3 / (q - 1); r = (1 + u + u * u / 3) * math.exp(-u)   # Matern 5/2, lengthscale 1/3, neighbouring levels
            N = [next((str(n) for n in range(2, 1001, 2) if P(n, phi, v, r) >= c), "$>1{,}000$") for c in (.6, .7, .8)]
            L.append(f"{f'{100 * phi:.0f}' + chr(92) + '%' if q == 5 else ''} & {q} & " + " & ".join(N) + f" & {dn(P(2, phi, v, r))} & {dn(P(6, phi, v, r, 1)) if phi > .1 else '--'} " + r"\\")
        L.append("\\addlinespace[2pt]")
    write("open", r"""\begin{table}[t]
\centering
\small
\caption{Number of event-free participants at the starting level that opens the next level at a fixed cutoff $\tau$, and the probabilities $P_2$ and $P_6'$ that set the cutoff $\tau_0$, the smaller of the two.}
\label{tab:open}
\begin{tabular}{@{}lcccccc@{}}
\toprule
Limit $\phi$ & Levels per agent & $\tau=0.60$ & $\tau=0.70$ & $\tau=0.80$ & $P_2$ & $P_6'$ \\
\midrule
""" + "\n".join(L[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
""")


if __name__ == "__main__":
    for f in (table1, scores, pairs, rule, hcurve, mech, appc, appd, mtab, extra, value, cbrule, other, review, corr, example, truth, opening): f()
