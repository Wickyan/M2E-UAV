import csv
import json
import math
import os
import tempfile
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def write_yaml_like(path, data):
    with open(path, "w", encoding="utf-8") as f:
        for key in sorted(data):
            f.write(f"{key}: {data[key]}\n")


def to_python_scalar(value):
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return value.detach().cpu().item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def clean_record(row):
    return {key: to_python_scalar(value) for key, value in row.items()}


def append_metrics_csv(path, row):
    row = clean_record(row)
    exists = os.path.exists(path)
    if not exists or os.path.getsize(path) == 0:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
        return

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        old_fields = list(reader.fieldnames or [])
        old_rows = list(reader)

    fieldnames = old_fields[:]
    for key in row:
        if key not in fieldnames:
            fieldnames.append(key)

    if fieldnames != old_fields:
        directory = os.path.dirname(path) or "."
        fd, tmp_path = tempfile.mkstemp(prefix=".metrics.", suffix=".csv", dir=directory)
        os.close(fd)
        with open(tmp_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for old_row in old_rows:
                writer.writerow(old_row)
            writer.writerow(row)
        os.replace(tmp_path, path)
        return

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writerow(row)


def save_json(path, data):
    data = clean_record(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def append_jsonl(path, row):
    row = clean_record(row)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def write_progress(run_dir, row):
    row = clean_record(row)
    row.setdefault("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))
    append_jsonl(os.path.join(run_dir, "progress.jsonl"), row)
    save_json(os.path.join(run_dir, "progress_latest.json"), row)


def gpu_memory_gb(device):
    if not torch.cuda.is_available() or device.type != "cuda":
        return {
            "gpu_mem_alloc_gb": 0.0,
            "gpu_mem_reserved_gb": 0.0,
            "gpu_mem_peak_alloc_gb": 0.0,
            "gpu_mem_peak_reserved_gb": 0.0,
        }
    return {
        "gpu_mem_alloc_gb": round(torch.cuda.memory_allocated(device) / (1024 ** 3), 3),
        "gpu_mem_reserved_gb": round(torch.cuda.memory_reserved(device) / (1024 ** 3), 3),
        "gpu_mem_peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3),
        "gpu_mem_peak_reserved_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3),
    }


class FocalLoss(nn.Module):
    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        return (alpha_t * (1.0 - pt) ** self.gamma * bce).mean()


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-5):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.smooth = float(smooth)

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).reshape(-1)
        targets = targets.reshape(-1)
        tp = (probs * targets).sum()
        fp = (probs * (1.0 - targets)).sum()
        fn = ((1.0 - probs) * targets).sum()
        score = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1.0 - score


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).reshape(-1)
        targets = targets.reshape(-1)
        intersection = (probs * targets).sum()
        score = (2.0 * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1.0 - score


def box_area(boxes):
    wh = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0.0)
    return wh[:, 0] * wh[:, 1]


def giou_loss(pred_boxes, target_boxes):
    pred_boxes = sanitize_boxes(pred_boxes)
    target_boxes = sanitize_boxes(target_boxes)

    lt = torch.maximum(pred_boxes[:, :2], target_boxes[:, :2])
    rb = torch.minimum(pred_boxes[:, 2:], target_boxes[:, 2:])
    inter_wh = (rb - lt).clamp_min(0.0)
    inter = inter_wh[:, 0] * inter_wh[:, 1]

    area_p = box_area(pred_boxes)
    area_t = box_area(target_boxes)
    union = area_p + area_t - inter
    iou = inter / union.clamp_min(1e-7)

    enc_lt = torch.minimum(pred_boxes[:, :2], target_boxes[:, :2])
    enc_rb = torch.maximum(pred_boxes[:, 2:], target_boxes[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp_min(0.0)
    enc_area = (enc_wh[:, 0] * enc_wh[:, 1]).clamp_min(1e-7)
    giou = iou - (enc_area - union) / enc_area
    return (1.0 - giou).mean()


def sanitize_boxes(boxes):
    x1 = torch.minimum(boxes[:, 0], boxes[:, 2])
    y1 = torch.minimum(boxes[:, 1], boxes[:, 3])
    x2 = torch.maximum(boxes[:, 0], boxes[:, 2])
    y2 = torch.maximum(boxes[:, 1], boxes[:, 3])
    eps = 1e-5
    x2 = torch.maximum(x2, x1 + eps)
    y2 = torch.maximum(y2, y1 + eps)
    return torch.stack([x1, y1, x2, y2], dim=1).clamp(0.0, 1.0)


def aligned_box_iou(pred_boxes, target_boxes):
    pred_boxes = sanitize_boxes(pred_boxes)
    target_boxes = sanitize_boxes(target_boxes)
    lt = torch.maximum(pred_boxes[:, :2], target_boxes[:, :2])
    rb = torch.minimum(pred_boxes[:, 2:], target_boxes[:, 2:])
    inter_wh = (rb - lt).clamp_min(0.0)
    inter = inter_wh[:, 0] * inter_wh[:, 1]
    union = box_area(pred_boxes) + box_area(target_boxes) - inter
    return inter / union.clamp_min(1e-8)


class MotionDetectionLoss(nn.Module):
    def __init__(
        self,
        focal_alpha=0.75,
        focal_gamma=2.0,
        seg_loss_type="tversky",
        tversky_weight=1.0,
        dice_weight=1.0,
        box_weight=2.0,
        motion_weight=0.1,
        conf_weight=0.5,
        objectness_weight=0.5,
    ):
        super().__init__()
        seg_loss_type = str(seg_loss_type).lower()
        if seg_loss_type not in {"tversky", "dice"}:
            raise ValueError(f"Unknown seg_loss_type: {seg_loss_type}")
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.seg_loss_type = seg_loss_type
        self.tversky = TverskyLoss()
        self.dice = DiceLoss()
        self.tversky_weight = float(tversky_weight)
        self.dice_weight = float(dice_weight)
        self.box_weight = float(box_weight)
        self.motion_weight = float(motion_weight)
        self.conf_weight = float(conf_weight)
        self.objectness_weight = float(objectness_weight)

    def forward(self, outputs, batch):
        labels = batch["labels"].float()
        seg_logits = outputs["seg_logits"]
        if self.seg_loss_type == "dice":
            shape_loss = self.dice_weight * self.dice(seg_logits, labels)
        else:
            shape_loss = self.tversky_weight * self.tversky(seg_logits, labels)
        seg_loss = self.focal(seg_logits, labels) + shape_loss

        conf_loss = seg_logits.new_tensor(0.0)
        if "conf_logits" in outputs and self.conf_weight > 0.0:
            conf_loss = F.binary_cross_entropy_with_logits(outputs["conf_logits"], labels)

        objectness_loss = seg_logits.new_tensor(0.0)
        has_object = batch["has_object"].float() > 0.5
        if "objectness_logits" in outputs and self.objectness_weight > 0.0:
            objectness_target = has_object.float()
            if "pred_box" in outputs:
                objectness_target = torch.zeros_like(objectness_target)
                if has_object.any():
                    with torch.no_grad():
                        quality = aligned_box_iou(
                            outputs["pred_box"].detach()[has_object],
                            batch["gt_box"].float()[has_object],
                        )
                    objectness_target[has_object] = quality.clamp(0.0, 1.0)
            objectness_loss = F.binary_cross_entropy_with_logits(
                outputs["objectness_logits"],
                objectness_target,
            )

        box_loss = seg_logits.new_tensor(0.0)
        if "pred_box" in outputs and has_object.any():
            pred = outputs["pred_box"][has_object]
            target = batch["gt_box"].float()[has_object]
            box_loss = giou_loss(pred, target) + F.smooth_l1_loss(sanitize_boxes(pred), sanitize_boxes(target))

        motion_loss = seg_logits.new_tensor(0.0)
        params = outputs.get("motion_params", None)
        if params is not None:
            motion_loss = motion_loss + params.pow(2).mean()
        if "motion_overflow" in outputs:
            motion_loss = motion_loss + outputs["motion_overflow"]

        total = (
            seg_loss
            + self.conf_weight * conf_loss
            + self.objectness_weight * objectness_loss
            + self.box_weight * box_loss
            + self.motion_weight * motion_loss
        )
        return {
            "loss": total,
            "seg_loss": seg_loss.detach(),
            "conf_loss": conf_loss.detach(),
            "objectness_loss": objectness_loss.detach(),
            "box_loss": box_loss.detach(),
            "motion_loss": motion_loss.detach(),
        }


def update_point_counts(counts, logits, labels, threshold=0.5):
    probs = torch.sigmoid(logits)
    preds = probs > threshold
    gt = labels > 0.5
    counts["tp"] += torch.logical_and(preds, gt).sum().item()
    counts["fp"] += torch.logical_and(preds, ~gt).sum().item()
    counts["fn"] += torch.logical_and(~preds, gt).sum().item()
    counts["tn"] += torch.logical_and(~preds, ~gt).sum().item()


def counts_to_metrics(counts):
    tp = float(counts.get("tp", 0.0))
    fp = float(counts.get("fp", 0.0))
    fn = float(counts.get("fn", 0.0))
    tn = float(counts.get("tn", 0.0))
    precision = tp / max(tp + fp, 1e-12)
    recall = tp / max(tp + fn, 1e-12)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1e-12)
    bg_iou = tn / max(tn + fp + fn, 1e-12)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "binary_miou": 0.5 * (iou + bg_iou),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def numpy_iou(box1, box2):
    if box1 is None or box2 is None:
        return 0.0
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter
    return 0.0 if union <= 0.0 else inter / union


def simple_dbscan_labels(points, eps, min_samples):
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    eps2 = float(eps) * float(eps)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0
    neighbors_cache = {}

    def region_query(i):
        if i not in neighbors_cache:
            diff = points - points[i]
            neighbors_cache[i] = np.flatnonzero(np.sum(diff * diff, axis=1) <= eps2)
        return neighbors_cache[i]

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neighbors = region_query(i)
        if len(neighbors) < min_samples:
            labels[i] = -1
            continue
        labels[i] = cluster_id
        seeds = list(neighbors)
        cursor = 0
        while cursor < len(seeds):
            j = seeds[cursor]
            if not visited[j]:
                visited[j] = True
                j_neighbors = region_query(j)
                if len(j_neighbors) >= min_samples:
                    for item in j_neighbors:
                        if item not in seeds:
                            seeds.append(int(item))
            if labels[j] == -1:
                labels[j] = cluster_id
            cursor += 1
        cluster_id += 1
    return labels


def mask_to_box(
    points,
    probs,
    threshold=0.5,
    use_dbscan=True,
    eps_px=15.0,
    min_samples=3,
    box_mode="dbscan",
    robust_quantile=0.02,
    score_mode="max",
    return_info=False,
):
    probs = np.asarray(probs).reshape(-1)
    points = np.asarray(points)
    mask = probs > threshold
    xy = points[:, :2].copy()
    xy[:, 0] *= 1280.0
    xy[:, 1] *= 720.0
    selected_idx = np.flatnonzero(mask)
    info = {
        "pred_point_count": int(len(selected_idx)),
        "dbscan_cluster_size": 0,
    }
    if len(selected_idx) == 0:
        result = (None, float(probs.max()) if len(probs) else 0.0)
        return (*result, info) if return_info else result
    selected = xy[selected_idx]
    selected_cluster_size = int(len(selected))

    mode = (box_mode or "dbscan").lower()
    do_dbscan = use_dbscan and mode in {"dbscan", "robust_dbscan"}
    if do_dbscan and len(selected) >= min_samples:
        try:
            from sklearn.cluster import DBSCAN

            clustering = DBSCAN(eps=eps_px, min_samples=min_samples).fit(selected)
            labels = clustering.labels_
        except Exception:
            labels = simple_dbscan_labels(selected, eps_px, min_samples)
        valid = labels != -1
        if np.any(valid):
            uniq, counts = np.unique(labels[valid], return_counts=True)
            label = uniq[np.argmax(counts)]
            keep = labels == label
            selected = selected[keep]
            selected_idx = selected_idx[keep]
            selected_cluster_size = int(keep.sum())
    info["dbscan_cluster_size"] = selected_cluster_size

    if len(selected) == 0:
        result = (None, float(probs.max()) if len(probs) else 0.0)
        return (*result, info) if return_info else result

    if mode in {"robust", "robust_dbscan"} and len(selected) >= 4:
        q = float(np.clip(robust_quantile, 0.0, 0.45))
        x1 = float(np.quantile(selected[:, 0], q))
        y1 = float(np.quantile(selected[:, 1], q))
        x2 = float(np.quantile(selected[:, 0], 1.0 - q))
        y2 = float(np.quantile(selected[:, 1], 1.0 - q))
        if x2 <= x1 or y2 <= y1:
            x1, y1 = selected[:, 0].min(), selected[:, 1].min()
            x2, y2 = selected[:, 0].max(), selected[:, 1].max()
    else:
        x1, y1 = selected[:, 0].min(), selected[:, 1].min()
        x2, y2 = selected[:, 0].max(), selected[:, 1].max()

    box = np.array(
        [
            x1 / 1280.0,
            y1 / 720.0,
            x2 / 1280.0,
            y2 / 720.0,
        ],
        dtype=np.float64,
    )

    selected_probs = probs[selected_idx]
    score_mode = (score_mode or "max").lower()
    if score_mode == "mean":
        score = float(selected_probs.mean())
    elif score_mode == "topk_mean":
        k = max(1, int(np.ceil(0.2 * len(selected_probs))))
        score = float(np.partition(selected_probs, -k)[-k:].mean())
    elif score_mode == "density":
        area = max(1.0, float((x2 - x1) * (y2 - y1)))
        score = float(selected_probs.mean() * np.log1p(len(selected_probs)) / np.log1p(area))
    elif score_mode == "mass":
        score = float(selected_probs.mean() * np.log1p(len(selected_probs)))
    else:
        score = float(selected_probs.max())
    result = (box, score)
    return (*result, info) if return_info else result


def compute_ap(records, iou_thr):
    num_gt = sum(1 for rec in records if rec["has_gt"])
    if num_gt == 0:
        return 0.0
    detections = sorted([rec for rec in records if rec["has_pred"]], key=lambda r: r["score"], reverse=True)
    if not detections:
        return 0.0
    tp = []
    fp = []
    matched = set()
    for rec in detections:
        if rec["has_gt"] and rec["sample_id"] not in matched and numpy_iou(rec["pred_box"], rec["gt_box"]) >= iou_thr:
            tp.append(1.0)
            fp.append(0.0)
            matched.add(rec["sample_id"])
        else:
            tp.append(0.0)
            fp.append(1.0)
    tp = np.cumsum(np.asarray(tp, dtype=np.float64))
    fp = np.cumsum(np.asarray(fp, dtype=np.float64))
    recall = tp / max(float(num_gt), 1.0)
    precision = tp / np.maximum(tp + fp, 1e-12)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def detection_metrics(records):
    aps = [compute_ap(records, thr) for thr in np.arange(0.50, 0.96, 0.05)]
    scores = []
    ious = []
    for rec in records:
        if rec.get("has_pred"):
            scores.append(float(rec.get("score", 0.0)))
            ious.append(numpy_iou(rec.get("pred_box"), rec.get("gt_box") if rec.get("has_gt") else None))
    score_iou_corr = None
    if len(scores) >= 2 and np.std(scores) > 1e-12 and np.std(ious) > 1e-12:
        score_iou_corr = float(np.corrcoef(np.asarray(scores), np.asarray(ious))[0, 1])
    return {
        "mAP50": compute_ap(records, 0.50),
        "mAP50_95": float(np.mean(aps)) if aps else 0.0,
        "num_gt": sum(1 for rec in records if rec["has_gt"]),
        "num_pred": sum(1 for rec in records if rec["has_pred"]),
        "score_iou_corr": score_iou_corr,
    }


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    device,
    use_dbscan=True,
    point_threshold=0.5,
    dbscan_eps=15.0,
    dbscan_min_samples=3,
    box_mode="dbscan",
    robust_quantile=0.02,
    score_mode="max",
    max_batches=0,
    zero_imu=False,
    shuffle_imu=False,
    shuffle_seed=3407,
):
    model.eval()
    counts = defaultdict(float)
    records = []
    scene_records = defaultdict(list)
    scene_counts = defaultdict(lambda: defaultdict(float))
    pred_point_counts = []
    dbscan_cluster_sizes = []

    for batch_index, batch in enumerate(loader):
        if max_batches and batch_index >= max_batches:
            break
        points = batch["points"].to(device, non_blocking=True).float()
        imu = batch["imu"].to(device, non_blocking=True).float()
        if zero_imu:
            imu = torch.zeros_like(imu)
        elif shuffle_imu and imu.size(0) > 1:
            generator = torch.Generator(device=imu.device)
            generator.manual_seed(int(shuffle_seed) + int(batch_index))
            imu = imu[torch.randperm(imu.size(0), device=imu.device, generator=generator)]
        labels = batch["labels"].to(device, non_blocking=True).float()
        outputs = model(points, imu)
        logits = outputs["seg_logits"]
        update_point_counts(counts, logits, labels, threshold=point_threshold)

        logits_cpu = logits.detach().cpu()
        probs = torch.sigmoid(logits_cpu).numpy()
        points_np = points.detach().cpu().numpy()
        labels_np = labels.detach().cpu().numpy()
        has_obj = batch["has_object"].detach().cpu().numpy() > 0.5
        gt_boxes = batch["gt_box"].detach().cpu().numpy()
        sample_ids = batch["sample_id"]
        scenes = batch["scene"]

        if "pred_box" in outputs:
            pred_boxes = outputs["pred_box"].detach().cpu().numpy()
            pred_scores = outputs["pred_score"].detach().cpu().numpy()
        else:
            pred_boxes = [None] * len(sample_ids)
            pred_scores = [0.0] * len(sample_ids)

        for i, sample_id in enumerate(sample_ids):
            update_point_counts(scene_counts[scenes[i]], logits_cpu[i], torch.from_numpy(labels_np[i]), threshold=point_threshold)
            if "pred_box" in outputs:
                pred_box = pred_boxes[i]
                score = float(pred_scores[i])
                has_pred = bool(score > 1e-8)
            else:
                pred_box, score, box_info = mask_to_box(
                    points_np[i],
                    probs[i],
                    threshold=point_threshold,
                    use_dbscan=use_dbscan,
                    eps_px=dbscan_eps,
                    min_samples=dbscan_min_samples,
                    box_mode=box_mode,
                    robust_quantile=robust_quantile,
                    score_mode=score_mode,
                    return_info=True,
                )
                pred_point_counts.append(box_info["pred_point_count"])
                dbscan_cluster_sizes.append(box_info["dbscan_cluster_size"])
                has_pred = pred_box is not None

            gt_box = gt_boxes[i] if has_obj[i] else None
            rec = {
                "sample_id": str(sample_id),
                "score": score,
                "has_pred": has_pred,
                "pred_box": None if pred_box is None else [float(x) for x in pred_box],
                "has_gt": bool(has_obj[i]),
                "gt_box": None if gt_box is None else [float(x) for x in gt_box],
            }
            records.append(rec)
            scene_records[scenes[i]].append(rec)

    full = counts_to_metrics(counts)
    full.update(detection_metrics(records))
    if pred_point_counts:
        pred_arr = np.asarray(pred_point_counts, dtype=np.float64)
        clu_arr = np.asarray(dbscan_cluster_sizes, dtype=np.float64)
        full.update(
            {
                "pred_point_count_mean": float(pred_arr.mean()),
                "pred_point_count_median": float(np.median(pred_arr)),
                "pred_point_count_p90": float(np.quantile(pred_arr, 0.9)),
                "dbscan_cluster_size_mean": float(clu_arr.mean()),
                "dbscan_cluster_size_median": float(np.median(clu_arr)),
                "dbscan_cluster_size_p90": float(np.quantile(clu_arr, 0.9)),
            }
        )

    scenes_out = {}
    for scene, recs in scene_records.items():
        scene_m = counts_to_metrics(scene_counts[scene])
        scene_m.update(detection_metrics(recs))
        scenes_out[scene] = scene_m
    return full, scenes_out


def metric_is_bad_after_warmup(metrics):
    return metrics.get("mAP50", 0.0) < 0.55 or metrics.get("f1", 0.0) < 0.80
