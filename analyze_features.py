"""
analyze_features.py - Susiha kung unsang feature ang makalahi sa OCCUPIED gikan sa VACANT.

Gamit: ayuhon ang false positives (basa nga aspalto = pula) ug false negatives (ngitngit nga sakyanan = berde).
Dili na manghuwam; ang datos ang mo-ingon kung unsa ang maayo nga feature.

Unsaon:
    python analyze_features.py --source sample_inputs/lot.mp4 --labels labels.json

Ang labels.json dili kinahanglan nga tibuok. Igo na ang 60-100 ka spaces basta naay halo nga
(1) sakyanan nga hayag, (2) ngitngit nga sakyanan, (3) walay sakyanan, (4) walay sakyanan pero basa/ngitngit ang aspalto.

Ang gawas:
    - table sa matag feature: AUC (0.5 = walay pulos, 1.0 = perpekto) ug best single-threshold accuracy
    - median sa matag klase
    - features.csv (i-share kung gusto nimo nga tan-awon nako)
"""

import argparse
import collections
import csv
import json

import numpy as np

import smartpark as sp
from tune import get_frames

FEATURES = ["e", "f", "f_center", "blob_frac", "solidity", "chroma_f", "dL", "detail"]


def auc(pos, neg):
    """AUC = tsansa nga mas taas ang value sa occupied kaysa sa vacant (tie = 0.5)."""
    pos = np.asarray(pos, dtype=float)[:, None]
    neg = np.asarray(neg, dtype=float)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


def best_threshold(values, truth_arr, higher_is_occupied):
    """
    Sulayi ang threshold sa tunga-tunga sa matag duha ka sunod nga value ug ibalik ang labing maayo
    (accuracy, threshold). Kung daghan ang parehas ang accuracy, kuhaa ang tunga-tunga sa grupo
    (mas luwas ni kaysa sa utlanan, kay dili sensitibo sa gamay nga kausaban).
    """
    u = np.unique(values)
    if len(u) < 2:
        return 0.0, float(u[0])
    mids = (u[:-1] + u[1:]) / 2.0
    accs = np.array([float((((values > t) if higher_is_occupied else (values < t)) == truth_arr).mean())
                     for t in mids])
    tied = np.where(accs >= accs.max() - 1e-12)[0]
    pick = tied[len(tied) // 2]
    return float(accs[pick]), float(mids[pick])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--spaces", default="spaces.json")
    p.add_argument("--frame", type=int, default=1)
    p.add_argument("--delta", type=float, default=None)
    p.add_argument("--rule", choices=["detail", "classic"], default="detail")
    p.add_argument("--detail", type=float, default=None,
                   help="threshold sa detail score para sa 'Karon nga settings' (gamiton sa validation)")
    p.add_argument("--vacant-ids", type=int, nargs="+", default=None)
    p.add_argument("--baseline-ids", type=int, nargs="+", default=None)
    p.add_argument("--global-ref", action="store_true")
    p.add_argument("--out", default="features.csv")
    args = p.parse_args()

    spaces, sp.FRAME_WIDTH = sp.load_spaces(args.spaces)
    sp.LOCAL_REF = not args.global_ref
    sp.EXTRA_FEATURES = True
    if args.delta is not None:
        sp.DELTA_T = args.delta
    sp.RULE = args.rule
    if args.detail is not None:
        sp.DETAIL_T = args.detail
    with open(args.labels, "r", encoding="utf-8") as f:
        truth = {int(k): v.lower() == "occupied" for k, v in json.load(f).items() if int(k) in spaces}

    first, target = get_frames(args.source, args.frame)
    stab = sp.Stabilizer(sp.resize_frame(first)) if args.frame > 1 and not sp.is_image(args.source) else None

    hist = lambda: {sid: {"edge": collections.deque(maxlen=1),
                          "foreign": collections.deque(maxlen=1)} for sid in spaces}
    state = {"asphalt": None}
    sp.process_frame(first, spaces, hist(), state, None, args.vacant_ids, args.baseline_ids)   # i-set ang references
    out, status, scores, masks = sp.process_frame(target, spaces, hist(), state, stab,
                                                  args.vacant_ids, args.baseline_ids)
    feats = state["features"]

    ids = sorted(truth)
    y = np.array([truth[i] for i in ids])
    n_occ, n_vac = int(y.sum()), int((~y).sum())
    print(f"Na-label: {len(ids)} spaces ({n_occ} occupied, {n_vac} vacant)")
    if n_occ == 0 or n_vac == 0:
        raise SystemExit("Kinahanglan naay duha ka klase (occupied ug vacant) sa labels.")

    # --- table sa matag feature ---
    rows = []
    for name in FEATURES:
        vals = np.array([feats[i][name] for i in ids])
        a = auc(vals[y], vals[~y])
        higher = a >= 0.5
        acc, thr = best_threshold(vals, y, higher)
        rows.append((max(a, 1 - a), name, higher, acc, thr,
                     float(np.median(vals[y])), float(np.median(vals[~y]))))
    rows.sort(reverse=True)

    print("\nFeature      AUC    best-acc  rule                    median(occ)  median(vac)")
    for a, name, higher, acc, thr, m_occ, m_vac in rows:
        rule = f"{name} {'>' if higher else '<'} {thr:.3f}"
        print(f"{name:<11}  {a:.3f}  {acc:>7.1%}   {rule:<22}  {m_occ:>10.3f}  {m_vac:>10.3f}")

    # --- gap sa labing maayo nga feature ---
    top = next(r for r in rows if r[1] == "detail")      # ang feature nga gamiton sa default nga rule
    vals = np.array([feats[i][top[1]] for i in ids])
    occ_v, vac_v = vals[y], vals[~y]
    print(f"\nGap sa '{top[1]}': occupied {occ_v.min():.3f} hangtod {occ_v.max():.3f} | "
          f"vacant {vac_v.min():.3f} hangtod {vac_v.max():.3f}")
    if top[2] and occ_v.min() > vac_v.max():            # limpyo kung ang pinakaubos nga occupied > pinakataas nga vacant
        print(f"  Limpyo ang pagkalahi. Luwas nga threshold: tunga-tunga sa {vac_v.max():.3f} ug {occ_v.min():.3f} "
              f"= {(vac_v.max() + occ_v.min()) / 2:.3f}")
    else:
        print("  Naay overlap sa duha ka klase (naay mga space nga dili makalahi); tan-awa ang listahan sa sayop sa ubos.")

    # --- karon nga resulta ---
    pred = np.array([status[i] for i in ids])
    wrong = [i for i, t, q in zip(ids, y, pred) if t != q]
    fp = [i for i in wrong if not truth[i]]
    fn = [i for i in wrong if truth[i]]
    print(f"\nKaron nga settings (rule={sp.RULE}, detail>{sp.DETAIL_T}): accuracy {float((pred == y).mean()):.1%}")
    print(f"  False positives (vacant pero pula): {fp}")
    print(f"  False negatives (occupied pero berde): {fn}")

    # --- features.csv ---
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "label", "predicted"] + FEATURES)
        for i in ids:
            w.writerow([i, "occupied" if truth[i] else "vacant",
                        "occupied" if status[i] else "vacant"] + [f"{feats[i][k]:.4f}" for k in FEATURES])
    print(f"\nNa-save ang {args.out}")


if __name__ == "__main__":
    main()