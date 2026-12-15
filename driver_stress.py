# Stress while driving: skin conductance, heart rate and breathing during rest vs real-world driving
# Record drive02 of the PhysioNet "Stress Recognition in Automobile Drivers" database (drivedb)
import sys, numpy as np, wfdb, neurokit2 as nk, matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks, welch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import balanced_accuracy_score

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
BLUE, RED, GREY = "#2f6fd6", "#d1495b", "#8a8a8a"

# local folder as first argument, otherwise download from PhysioNet
rec = wfdb.rdrecord(f"{sys.argv[1]}/drive02" if len(sys.argv) > 1 else "drive02",
                    pn_dir=None if len(sys.argv) > 1 else "drivedb", smooth_frames=False)
sig = {n: rec.e_p_signal[i] for i, n in enumerate(rec.sig_name)}
fs = {n: rec.fs * rec.samps_per_frame[i] for i, n in enumerate(rec.sig_name)}   # ECG 496 Hz, GSR/RESP 31 Hz

# segment boundaries: marker presses by the experimenter (setup noise before minute 5 is skipped)
m = sig["marker"]; up = np.where((m[1:] > 50) & (m[:-1] <= 50))[0] / fs["marker"] / 60
marks = [x for x in up if x > 5]
marks = [x for i, x in enumerate(marks) if i == 0 or x - marks[i - 1] > 0.1]
start, drive_on, drive_off, end = marks[0], marks[1], marks[-2], marks[-1]
print("marker presses (min):", " ".join(f"{x:.1f}" for x in marks))
print(f"rest {start:.1f}-{drive_on:.1f} min, driving {drive_on:.1f}-{drive_off:.1f} min, rest {drive_off:.1f}-{end:.1f} min")

# features in 1-minute windows
ecg, gsr, resp = sig["ECG"], sig["foot GSR"], sig["RESP"]
fe, fg = fs["ECG"], fs["foot GSR"]
rpk = nk.ecg_peaks(nk.ecg_clean(ecg, sampling_rate=fe), sampling_rate=fe)[1]["ECG_R_Peaks"] / fe / 60   # minutes
b, a = butter(2, 1, btype="low", fs=fg); gsr_s = filtfilt(b, a, gsr)
b, a = butter(2, [0.1, 0.7], btype="band", fs=fg); resp_f = filtfilt(b, a, resp)
# skin conductance responses: peaks rising at least 0.05 units above their surroundings
scr = find_peaks(gsr_s, prominence=0.05, distance=int(2 * fg))[0] / fg / 60

rows = []
for w0 in np.arange(np.ceil(start), np.floor(end) - 1 + 1e-9):
    w1 = w0 + 1
    if w0 < drive_on <= w1 or w0 < drive_off <= w1: continue        # skip windows that straddle a transition
    beats = rpk[(rpk >= w0) & (rpk < w1)]; rr = np.diff(beats) * 60
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    rr = rr[np.abs(rr - np.median(rr)) < 0.3 * np.median(rr)]       # drop misdetected beats
    g = gsr_s[int(w0 * 60 * fg):int(w1 * 60 * fg)]
    f, p = welch(resp_f[int(w0 * 60 * fg):int(w1 * 60 * fg)], fs=fg, nperseg=int(60 * fg), nfft=8192)
    k = (f > 0.1) & (f < 0.7)
    rows.append([w0, 60 / rr.mean(), 1000 * np.sqrt(np.mean(np.diff(rr) ** 2)), g.mean(),
                 np.sum((scr >= w0) & (scr < w1)), 60 * f[k][np.argmax(p[k])], drive_on <= w0 < drive_off])
X = np.array(rows, dtype=float); t, y = X[:, 0], X[:, -1].astype(int)
names = ["Heart rate (bpm)", "RMSSD (ms)", "Skin conductance level", "Skin conductance responses / min", "Breathing rate (breaths/min)"]
F = X[:, 1:6]

print(f"\n{len(y)} one-minute windows: {np.sum(y == 0)} rest, {np.sum(y == 1)} driving")
print(f"{'feature':34s} {'rest':>14s} {'driving':>14s}  Cohen's d")
for j, n in enumerate(names):
    r0, r1 = F[y == 0, j], F[y == 1, j]
    d = (r1.mean() - r0.mean()) / np.sqrt((r0.var(ddof=1) + r1.var(ddof=1)) / 2)
    print(f"{n:34s} {r0.mean():7.2f} ± {r0.std():5.2f} {r1.mean():7.2f} ± {r1.std():5.2f}  {d:+.2f}")

# can a classifier tell rest from driving? random minutes vs a split in time
clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
rand = np.mean([cross_val_score(clf, F, y, cv=StratifiedKFold(5, shuffle=True, random_state=s), scoring="balanced_accuracy").mean() for s in range(20)])
mid = (drive_on + drive_off) / 2
train = t < mid; test = ~train                                       # first rest + first half of driving -> rest of the record
clf.fit(F[train], y[train]); chrono = balanced_accuracy_score(y[test], clf.predict(F[test]))
single = {}
for j, n in enumerate(names):
    clf.fit(F[train][:, [j]], y[train]); single[n] = balanced_accuracy_score(y[test], clf.predict(F[test][:, [j]]))
print(f"\nbalanced accuracy, random 5-fold over minutes: {rand:.1%}")
print(f"balanced accuracy, train on first half, test on second half: {chrono:.1%}")
for n, v in single.items(): print(f"   {n:34s} alone: {v:.1%}")

# ---- figures
fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
tg = np.arange(len(gsr_s)) / fg / 60; keep = (tg >= start) & (tg <= end)
ax[0].plot(tg[keep], gsr_s[keep], color=BLUE, lw=1); ax[0].set_ylabel("Foot skin\nconductance")
ax[1].plot(t + 0.5, F[:, 0], "o-", color=RED, ms=3, lw=1); ax[1].set_ylabel("Heart rate\n(bpm)")
ax[2].plot(t + 0.5, F[:, 4], "o-", color=GREY, ms=3, lw=1); ax[2].set_ylabel("Breathing rate\n(breaths/min)"); ax[2].set_xlabel("Time (min)")
for a_ in ax:
    for lo, hi in [(start, drive_on), (drive_off, end)]: a_.axvspan(lo, hi, color="#e8eef9", zorder=0)
    for x in marks[1:-1]: a_.axvline(x, color=GREY, lw=.6, ls=":")
ax[0].text((start + drive_on) / 2, ax[0].get_ylim()[1] * .92, "rest", ha="center", color=GREY)
ax[0].text((drive_on + drive_off) / 2, ax[0].get_ylim()[1] * .92, "driving (dotted lines: segment markers)", ha="center", color=GREY)
ax[0].text((drive_off + end) / 2, ax[0].get_ylim()[1] * .92, "rest", ha="center", color=GREY)
fig.suptitle("One drive, 79 minutes: skin conductance jumps with traffic events, heart rate and breathing rise more gently", fontsize=11)
fig.tight_layout(); fig.savefig("figures/drive_1_overview.png"); plt.close(fig)

fig, ax = plt.subplots(1, 5, figsize=(13, 3.6))
rng = np.random.default_rng(0)
for j, n in enumerate(names):
    for c, col in [(0, GREY), (1, RED)]:
        v = F[y == c, j]; ax[j].scatter(c + rng.uniform(-.15, .15, len(v)), v, s=10, color=col, alpha=.6)
        ax[j].plot([c - .25, c + .25], [np.median(v)] * 2, color="black", lw=2)
    ax[j].set_xticks([0, 1], ["rest", "driving"]); ax[j].set_title(n.replace(" (", "\n("), fontsize=9); ax[j].set_xlim(-.6, 1.6)
fig.suptitle("Each dot is one minute (black line: median)", fontsize=11)
fig.tight_layout(); fig.savefig("figures/drive_2_rest_vs_driving.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.6))
labels = ["All features,\nrandom minutes", "All features,\nsplit in time"] + [n.split(" (")[0].replace("Skin conductance", "SC").replace(" responses / min", " responses") + "\nalone, split in time" for n in names]
vals = [rand, chrono] + list(single.values())
ax.barh(range(len(vals))[::-1], vals, color=[GREY, BLUE] + [BLUE] * len(single), alpha=.85)
for i, v in enumerate(vals): ax.text(v + .01, len(vals) - 1 - i, f"{v:.0%}", va="center", fontsize=9)
ax.set_yticks(range(len(vals))[::-1], labels, fontsize=8); ax.axvline(.5, color=GREY, ls="--", lw=1); ax.set_xlim(0, 1.1)
ax.set_xlabel("Balanced accuracy, rest vs driving (dashed: chance)")
fig.tight_layout(); fig.savefig("figures/drive_3_classifier.png"); plt.close(fig)
