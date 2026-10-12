"""
evaluate_frames.py - Test sa SmartPark sa daghang frames gamit ang parehas nga labels.json.

Ngano nga mo-work ni: ang mga nakaparke nga sakyanan dili mo-lihok sulod sa pipila ka segundo,
mao nga ang labels sa usa ka frame (pananglitan 532) husto gihapon sa mga duol nga frames.
Ang drone mo-uyog, ang suga mausab, ug ang video noise lahi kada frame, mao nga mao ni ang test
sa stabilizer ug sa threshold sa tinuod nga kahimtang.

Unsaon:
    python evaluate_frames.py --source DJI_0012.mp4 --labels labels.json --detail 0.20 --baseline-ids 26 43
    python evaluate_frames.py --source DJI_0012.mp4 --labels labels.json --detail 0.20 --step 50 --max 20
    python evaluate_frames.py --source DJI_0012.mp4 --labels labels.json --detail 0.20 --frames 100 300 532 700

Pasidaan: kung naay sakyanan nga mi-alis o miabot sa taliwala, ang mga space nga maapektohan
mogawas nga sayop. Susiha ang video para sa ID nga mogawas sa "wrong".
"""

import argparse
import collections
import json
import os

import cv2
import numpy as np

import smartpark as sp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--spaces", default="spaces.json")
    p.add_argument("--rule", choices=["detail", "classic"], default="detail")
    p.add_argument("--detail", type=float, default=None)
    p.add_argument("--vacant-ids", type=int, nargs="+", default=None)
    p.add_argument("--baseline-ids", type=int, nargs="+", default=None)
    p.add_argument("--frames", type=int, nargs="+", default=None, help="piho nga frame numbers")
    p.add_argument("--step", type=int, default=100, help="kada pila ka frames (kung walay --frames)")
    p.add_argument("--max", type=int, default=12, help="maximum nga gidaghanon sa frames nga i-test")
    p.add_argument("--no-stabilize", action="store_true")
    p.add_argument("--sweep", nargs="*", type=float, default=None,
                   help="sulayi ang daghang detail thresholds sa tanang frames (walay value = 0.10 hangtod 0.30)")
    p.add_argument("--save-images", action="store_true",
                   help="i-save ang annotated frame (sayop nga spaces naay magenta nga outline) sa eval_frames/")
    args = p.parse_args()

    spaces, sp.FRAME_WIDTH = sp.load_spaces(args.spaces)
    sp.RULE = args.rule
    if args.detail is not None:
        sp.DETAIL_T = args.detail
    with open(args.labels, "r", encoding="utf-8") as f:
        truth = {int(k): v.lower() == "occupied" for k, v in json.load(f).items() if int(k) in spaces}

    cap = cv2.VideoCapture(args.source)
    ok, first = cap.read()
    if not ok:
        raise SystemExit("Dili ma-open ang video.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10 ** 9

    if args.frames:
        targets = sorted(set(args.frames))
    else:
        targets = list(range(args.step, total + 1, args.step))[:args.max]
    targets_set = set(targets)

    stab = None if args.no_stabilize else sp.Stabilizer(sp.resize_frame(first))
    state = {"asphalt": None}

    def fresh_history():
        return {sid: {"edge": collections.deque(maxlen=1), "foreign": collections.deque(maxlen=1)}
                for sid in spaces}

    # i-proseso una ang reference frame aron ma-set ang asphalt ug baseline
    sp.process_frame(first, spaces, fresh_history(), state, None, args.vacant_ids, args.baseline_ids)

    print(f"Rule: {sp.RULE}" + (f" (detail > {sp.DETAIL_T})" if sp.RULE == "detail" else "") +
          f" | labels: {len(truth)} spaces | frames: {len(targets)}\n")
    print("Frame   Stab    Accuracy   FP   FN   Sayop nga IDs")

    results = []
    details = []        # [(frame, {sid: detail score})] para sa --sweep
    if args.save_images:
        os.makedirs("eval_frames", exist_ok=True)

    def check(idx, frame):
        """I-proseso ug i-score ang usa ka frame, dayon i-print ang linya."""
        out, status, scores, _ = sp.process_frame(frame, spaces, fresh_history(), state, stab,
                                                  args.vacant_ids, args.baseline_ids)
        details.append((idx, {sid: scores[sid][2] for sid in truth}))
        wrong = [sid for sid in truth if status[sid] != truth[sid]]
        fp = sum(1 for sid in wrong if not truth[sid])
        fn = sum(1 for sid in wrong if truth[sid])
        acc = 1 - len(wrong) / len(truth)
        locked = "LOCK" if (stab is None or stab.locked) else "LOST"
        shown = str(sorted(wrong)[:10]) + (" ..." if len(wrong) > 10 else "")
        print(f"{idx:<7} {locked:<7} {acc:>7.1%}   {fp:<4} {fn:<4} {shown if wrong else '-'}")
        results.append((idx, acc, wrong))
        if args.save_images:
            # magenta outline = sayop nga space; FP = vacant pero pula, FN = occupied pero berde
            for sid in wrong:
                poly = spaces[sid].astype(np.int32)
                cv2.polylines(out, [poly], True, (255, 0, 255), 3)
                cx, cy = poly.mean(axis=0).astype(int)
                cv2.putText(out, ("FP" if not truth[sid] else "FN"), (cx - 10, cy - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            cv2.imwrite(os.path.join("eval_frames", f"frame_{idx:05d}.png"), out)

    if 1 in targets_set:            # ang unang frame na-basa na sa ibabaw
        check(1, first)
    idx = 1
    while idx < max(targets):
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if idx in targets_set:
            check(idx, frame)
    cap.release()

    if not results:
        raise SystemExit("Walay frames nga na-test (mubo ang video, o sayop ang --frames).")
    accs = np.array([r[1] for r in results])
    print(f"\nFrames nga na-test: {len(results)}")
    print(f"Average accuracy: {accs.mean():.1%} | pinakaubos: {accs.min():.1%} | pinakataas: {accs.max():.1%}")

    # --- sweep sa detail thresholds sa tanang frames ---
    if args.sweep is not None:
        thresholds = args.sweep or [round(x, 2) for x in np.arange(0.06, 0.361, 0.02)]
        print("\nDetail threshold sweep (tanang frames):")
        print("threshold  avg-acc  min-acc  total FP  total FN")
        rows = []
        for t in thresholds:
            accs_t, fps, fns = [], 0, 0
            for _, det in details:
                wrong = [sid for sid in truth if (det[sid] > t) != truth[sid]]
                fps += sum(1 for sid in wrong if not truth[sid])
                fns += sum(1 for sid in wrong if truth[sid])
                accs_t.append(1 - len(wrong) / len(truth))
            rows.append((float(np.mean(accs_t)), float(np.min(accs_t)), t, fps, fns))
            print(f"{t:<9}  {np.mean(accs_t):>7.2%}  {np.min(accs_t):>7.2%}  {fps:>8}  {fns:>8}")
        # kung daghan ang parehas ang kinatas-an nga avg, kuhaa ang tunga-tunga (mas luwas kaysa sa utlanan)
        top_avg = max(r[0] for r in rows)
        tied = sorted(r[2] for r in rows if r[0] >= top_avg - 1e-9)
        pick = tied[len(tied) // 2]
        print(f"Pinakamaayo: --detail {pick} (avg {top_avg:.2%})"
              + (f"; parehas ang resulta gikan sa {tied[0]} hangtod {tied[-1]}" if len(tied) > 1 else ""))
        if pick <= min(thresholds) or pick >= max(thresholds):
            print("  PASIDAAN: naa sa utlanan sa gisulayan nga range ang pinakamaayo. "
                  "Sulayi ang mas lapad nga range, pananglitan --sweep 0.02 0.04 0.06 0.08 0.10")

    # mga space nga balik-balik nga sayop (lagmit mali ang label o naay problema sa space)
    counter = collections.Counter(sid for _, _, w in results for sid in w)
    repeat = [(sid, c) for sid, c in counter.most_common() if c >= max(2, len(results) // 2)]
    if repeat:
        print("Balik-balik nga sayop (susiha ang label o ang video para sa mga ID): " +
              ", ".join(f"#{sid} ({c}/{len(results)})" for sid, c in repeat[:15]))


if __name__ == "__main__":
    main()