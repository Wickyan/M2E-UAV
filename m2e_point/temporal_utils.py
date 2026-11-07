import csv
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np


P6_TGR_SCALES = (0.90, 0.94, 0.97, 1.03, 1.06, 1.10)


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def save_json(path, data):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(clean_json(data), handle, indent=2, sort_keys=True)


def clean_json(value):
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def write_csv(path, rows, fieldnames=None):
    ensure_dir(os.path.dirname(path))
    rows = list(rows)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: clean_json(row.get(key, "")) for key in fieldnames})


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def sanitize_box(box):
    if box is None:
        return None
    b = np.asarray(box, dtype=np.float32).reshape(-1)
    if b.size < 4 or not np.isfinite(b[:4]).all():
        return None
    x1 = min(float(b[0]), float(b[2]))
    y1 = min(float(b[1]), float(b[3]))
    x2 = max(float(b[0]), float(b[2]))
    y2 = max(float(b[1]), float(b[3]))
    eps = 1e-6
    x1 = float(np.clip(x1, 0.0, 1.0))
    y1 = float(np.clip(y1, 0.0, 1.0))
    x2 = float(np.clip(max(x2, x1 + eps), 0.0, 1.0))
    y2 = float(np.clip(max(y2, y1 + eps), 0.0, 1.0))
    if x2 <= x1 or y2 <= y1:
        return None
    return np.asarray([x1, y1, x2, y2], dtype=np.float32)


def numpy_iou(box_a, box_b):
    a = sanitize_box(box_a)
    b = sanitize_box(box_b)
    if a is None or b is None:
        return 0.0
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-12 else 0.0


def compute_ap(records, iou_thr):
    num_gt = sum(1 for row in records if row["has_gt"])
    if num_gt == 0:
        return 0.0
    detections = sorted([row for row in records if row["has_pred"]], key=lambda row: row["score"], reverse=True)
    if not detections:
        return 0.0
    tp = []
    fp = []
    matched = set()
    for row in detections:
        ok = (
            row["has_gt"]
            and row["sample_id"] not in matched
            and numpy_iou(row["pred_box"], row["gt_box"]) >= float(iou_thr)
        )
        if ok:
            tp.append(1.0)
            fp.append(0.0)
            matched.add(row["sample_id"])
        else:
            tp.append(0.0)
            fp.append(1.0)
    tp = np.cumsum(np.asarray(tp, dtype=np.float64))
    fp = np.cumsum(np.asarray(fp, dtype=np.float64))
    recall = tp / max(float(num_gt), 1.0)
    precision = tp / np.maximum(tp + fp, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(mpre) - 1, 0, -1):
        mpre[index - 1] = max(mpre[index - 1], mpre[index])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def detection_metrics(records):
    records = list(records)
    aps = [compute_ap(records, thr) for thr in np.arange(0.50, 0.96, 0.05)]
    tp = fp = fn = 0
    for row in records:
        if row["has_pred"] and row["has_gt"] and numpy_iou(row["pred_box"], row["gt_box"]) >= 0.5:
            tp += 1
        elif row["has_pred"]:
            fp += 1
        if row["has_gt"] and not (row["has_pred"] and numpy_iou(row["pred_box"], row["gt_box"]) >= 0.5):
            fn += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "mAP50": compute_ap(records, 0.50),
        "mAP50_95": float(np.mean(aps)) if aps else 0.0,
        "AP75": compute_ap(records, 0.75),
        "AP90": compute_ap(records, 0.90),
        "det_precision": float(precision),
        "det_recall": float(recall),
        "det_f1": float(f1),
        "det_tp": int(tp),
        "det_fp": int(fp),
        "det_fn": int(fn),
        "num_gt": sum(1 for row in records if row["has_gt"]),
        "num_pred": sum(1 for row in records if row["has_pred"]),
    }


def scene_from_sample_id(sample_id):
    parts = str(sample_id).split("_")
    return "_".join(parts[:3]) if len(parts) >= 3 else "unknown"


def index_from_sample_id(sample_id):
    match = re.search(r"_(\d+)$", str(sample_id))
    return int(match.group(1)) if match else None


def build_temporal_links(sample_ids):
    by_scene = defaultdict(list)
    for index, sid in enumerate(sample_ids):
        by_scene[scene_from_sample_id(sid)].append((index_from_sample_id(sid), index, sid))
    links = [None] * len(sample_ids)
    for items in by_scene.values():
        items = sorted(items, key=lambda row: (-1 if row[0] is None else row[0], row[2]))
        pos_by_index = {item[1]: pos for pos, item in enumerate(items)}
        for current_idx, original_i, sid in items:
            pos = pos_by_index[original_i]
            prev = items[pos - 1] if pos - 1 >= 0 else None
            prev2 = items[pos - 2] if pos - 2 >= 0 else None
            valid_prev = bool(prev and current_idx is not None and prev[0] is not None and current_idx - prev[0] == 1)
            valid_prev2 = bool(prev2 and current_idx is not None and prev2[0] is not None and current_idx - prev2[0] == 2)
            links[original_i] = {
                "sample_id": sid,
                "prev_sample_id": prev[2] if valid_prev else "",
                "prev2_sample_id": prev2[2] if valid_prev2 else "",
            }
    return links


def scale_box(box, scale):
    b = sanitize_box(box)
    if b is None:
        return None
    cx = 0.5 * (b[0] + b[2])
    cy = 0.5 * (b[1] + b[3])
    w = (b[2] - b[0]) * float(scale)
    h = (b[3] - b[1]) * float(scale)
    return sanitize_box([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h])


def average_box(box_a, box_b):
    a = sanitize_box(box_a)
    b = sanitize_box(box_b)
    if a is None or b is None:
        return None
    return sanitize_box(0.5 * (a + b))


def linear_box(prev, prev2):
    p = sanitize_box(prev)
    p2 = sanitize_box(prev2)
    if p is None or p2 is None:
        return None
    return sanitize_box(p + (p - p2))


def candidate_boxes(cache, index, scales=P6_TGR_SCALES):
    sample_ids = [str(x) for x in cache["sample_ids"]]
    links = build_temporal_links(sample_ids)
    id_to_idx = {sid: i for i, sid in enumerate(sample_ids)}
    return candidate_boxes_from_links(cache, index, id_to_idx, links, scales)


def candidate_boxes_from_links(cache, index, id_to_idx, links, scales=P6_TGR_SCALES):
    current = cache["pred_boxes"][index] if int(cache["has_pred"][index]) else None
    candidates = [("current", sanitize_box(current))]
    for scale in scales:
        candidates.append((f"current_scale_{scale:.2f}", scale_box(current, scale)))
    prev_i = id_to_idx.get(links[index].get("prev_sample_id", ""))
    prev2_i = id_to_idx.get(links[index].get("prev2_sample_id", ""))
    prev = cache["pred_boxes"][prev_i] if prev_i is not None and int(cache["has_pred"][prev_i]) else None
    prev2 = cache["pred_boxes"][prev2_i] if prev2_i is not None and int(cache["has_pred"][prev2_i]) else None
    candidates.append(("prev_direct", sanitize_box(prev)))
    candidates.append(("prev_current_mean", average_box(current, prev)))
    candidates.append(("linear", linear_box(prev, prev2)))
    return candidates


def records_from_arrays(sample_ids, boxes, scores, gt_boxes, has_pred=None):
    records = []
    if has_pred is None:
        has_pred = [sanitize_box(box) is not None for box in boxes]
    for sid, box, score, gt, ok in zip(sample_ids, boxes, scores, gt_boxes, has_pred):
        pred = sanitize_box(box) if bool(ok) else None
        records.append(
            {
                "sample_id": str(sid),
                "score": float(score),
                "has_pred": pred is not None,
                "pred_box": pred.astype(float).tolist() if pred is not None else None,
                "has_gt": True,
                "gt_box": sanitize_box(gt).astype(float).tolist(),
            }
        )
    return records


def summarize_before_after(before_iou, after_iou):
    before = np.asarray(before_iou, dtype=np.float64)
    after = np.asarray(after_iou, dtype=np.float64)
    valid = np.isfinite(before) & np.isfinite(after)
    if valid.sum() == 0:
        return {}
    delta = after[valid] - before[valid]
    good = before[valid] >= 0.75
    return {
        "mean_iou_before": float(before[valid].mean()),
        "mean_iou_after": float(after[valid].mean()),
        "mean_iou_delta": float(delta.mean()),
        "improved_ratio": float(np.mean(delta > 1e-6)),
        "harmed_ratio": float(np.mean(delta < -1e-6)),
        "good_case_harmed_ratio": float(np.mean(delta[good] < -1e-6)) if good.any() else 0.0,
    }
