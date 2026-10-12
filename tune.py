"""
tune.py - Pangitaa ang labing maayo nga thresholds gamit ang manual labels.

Unsaon:
    python tune.py --source sample_inputs/lot.mp4 --labels labels.json
    python tune.py --source sample_inputs/lot.mp4 --labels labels.json --frame 300

Ang --frame mao ang frame number diin gihimo ang labels (default 1 = una nga frame).
Mo-test ni og daghang kombinasyon sa DELTA_T, FOREIGN_RATIO, ug OCCUPIED_RATIO, dayon
ipakita ang pinakamaayo ug ang command nga imong gamiton.

Pasidaan: ayaw i-evaluate ang final nga resulta sa parehas nga frame nga gigamit sa pag-tune.
Mag-label og ikaduhang frame para sa tinuod nga test.
"""

import argparse
import collections
import itertools
import json

import cv2

import smartpark as sp

DELTAS = [8, 10, 12, 14, 18, 22]
FOREIGNS = [0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.40]
EDGES = [0.06, 0.08, 0.12, 0.18, 0.25]
DETAILS = [0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.25, 0.30, 0.40]


def metrics(pred, truth):
    """Mo-return og (accuracy, precision, recall, f1, wrong_ids). Positive = occupied."""
    tp = sum(1 for k in truth if truth[k] and pred[k])
    tn = sum(1 for k in truth if not truth[k] and not pred[k])
    fp = sum(1 for k in truth if not truth[k] and pred[k])
    fn = sum(1 for k in truth if truth[k] and not pred[k])
    acc = (tp + tn) / len(truth)
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    wrong = [k for k in truth if truth[k] != pred[k]]
    return acc, prec, rec, f1, wrong


def get_frames(source, frame_no):
    """Kuhaa ang reference (una) nga frame ug ang target nga frame."""
    if sp.is_image(source):
        img = cv2.imread(source)
        return img, img
    cap = cv2.VideoCapture(source)
    ok, first = cap.read()
    target = first
    for _ in range(frame_no - 1):
        ok, target = cap.read()
        if not ok:
            raise SystemExit("Mubo ang video kaysa sa --frame.")
    cap.release()
    return first, target


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--spaces", default="spaces.json")
    p.add_argument("--frame", type=int, default=1)
    p.add_argument("--vacant-ids", type=int, nargs="+", default=None)
    p.add_argument("--baseline-ids", type=int, nargs="+", default=None)
    p.add_argument("--global-ref", action="store_true")
    args = p.parse_args()

    spaces, sp.FRAME_WIDTH = sp.load_spaces(args.spaces)
    sp.LOCAL_REF = not args.global_ref
    with open(args.labels, "r", encoding="utf-8") as f:
        truth = {int(k): v.lower() == "occupied" for k, v in json.load(f).items() if int(k) in spaces}

    first, target = get_frames(args.source, args.frame)
    stab = sp.Stabilizer(sp.resize_frame(first)) if args.frame > 1 and not sp.is_image(args.source) else None

    # 1. kuhaa ang (edge, foreign) scores para sa matag DELTA_T
    all_scores = {}
    for delta in DELTAS:
        sp.DELTA_T = delta
        state = {"asphalt": None}
        hist = lambda: {sid: {"edge": collections.deque(maxlen=1),
                              "foreign": collections.deque(maxlen=1)} for sid in spaces}
        # i-proseso una ang reference frame aron ma-set ang asphalt/baseline
        sp.process_frame(first, spaces, hist(), state, None, args.vacant_ids, args.baseline_ids)
        _, _, scores, _ = sp.process_frame(target, spaces, hist(), state, stab,
                                           args.vacant_ids, args.baseline_ids)
        all_scores[delta] = scores
        print(f"delta {delta} nahuman")

    # 2. sulayi ang tanang kombinasyon sa thresholds
    results = []
    for delta, fth, eth in itertools.product(DELTAS, FOREIGNS, EDGES):
        sc = all_scores[delta]
        pred = {sid: (sc[sid][0] > eth) or (sc[sid][1] > fth) for sid in truth}
        acc, prec, rec, f1, wrong = metrics(pred, truth)
        results.append((f1, acc, prec, rec, delta, fth, eth, wrong))
    # kung parehas ang score, pilia ang mas konserbatibo (mas taas nga thresholds = mas gamay ang false positives)
    results.sort(key=lambda r: (r[0], r[1], r[4], r[5], r[6]), reverse=True)

    # --- DETAIL rule (ang default): ang detail score wala magdepende sa delta ---
    sc0 = all_scores[DELTAS[0]]
    detail_rows = []
    for dth in DETAILS:
        pred = {sid: sc0[sid][2] > dth for sid in truth}
        acc, prec, rec, f1, wrong = metrics(pred, truth)
        detail_rows.append((f1, acc, prec, rec, dth, wrong))
    print("\n=== DETAIL rule (default) ===")
    print("  F1     Acc    Prec   Recall  detail")
    for f1, acc, prec, rec, dth, _ in sorted(detail_rows, key=lambda r: (r[0], r[1]), reverse=True)[:5]:
        print(f"  {f1:.3f}  {acc:.3f}  {prec:.3f}  {rec:.3f}   {dth}")
    print("\n=== CLASSIC rule (edge + kolor) ===")
    print(f"\nSpaces nga na-label: {len(truth)}\nPinakamaayong 8 ka kombinasyon:")
    print("  F1     Acc    Prec   Recall  delta  foreign  edge")
    for f1, acc, prec, rec, d, fth, eth, _ in results[:8]:
        print(f"  {f1:.3f}  {acc:.3f}  {prec:.3f}  {rec:.3f}   {d:<5}  {fth:<7}  {eth}")

    f1, acc, prec, rec, d, fth, eth, wrong = results[0]
    print(f"\nSayop gihapon sa pinakamaayo ({len(wrong)}): {sorted(wrong)}")
    print(f"\nSulayi (classic):\npython smartpark.py --source {args.source} --rule classic --delta {d} --foreign {fth} --threshold {eth}")
    # kung daghan ang parehas ka maayo, kuhaa ang tunga-tunga nga threshold -- mas luwas
    # kaysa sa utlanan, kay dili kaayo sensitibo sa gamay nga kausaban sa suga o noise
    top = max(r[0] for r in detail_rows)
    tied = sorted(r[4] for r in detail_rows if r[0] >= top - 1e-9)
    best_d = tied[len(tied) // 2]
    if len(tied) > 1:
        print(f"(parehas ang resulta gikan sa {tied[0]} hangtod {tied[-1]}; gikuha ang tunga-tunga)")
    print(f"Sulayi (detail):\npython smartpark.py --source {args.source} --detail {best_d}")


if __name__ == "__main__":
    main()