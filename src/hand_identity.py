"""Assign detected hands to anatomical sides using pose and track continuity."""
from itertools import permutations

import numpy as np


def assign_hands(pose_xy, detections, labels, previous, shoulder_width,
                 pose_weight=1.0, motion_weight=0.75, label_weight=0.10):
    """Return side indices, margin, using only available observations.

    `detections` contains one or two image wrist positions. Side index 0 is
    MediaPipe pose left, 1 is pose right. Distances are in shoulder widths.
    """
    if not 0 < shoulder_width or len(detections) != len(labels) or len(detections) > 2:
        raise ValueError("Invalid hand assignment inputs")
    if not detections:
        return (), np.nan
    proposals = list(permutations((0, 1), len(detections)))
    costs = []
    for proposal in proposals:
        cost = 0.0
        for point, label, side in zip(detections, labels, proposal):
            if np.isfinite(pose_xy[side]).all():
                cost += pose_weight * np.linalg.norm(point - pose_xy[side]) / shoulder_width
            if previous[side] is not None and np.isfinite(previous[side]).all():
                cost += motion_weight * np.linalg.norm(point - previous[side]) / shoulder_width
            if label != side:
                cost += label_weight
        costs.append(cost)
    order = np.argsort(costs)
    margin = float(costs[order[1]] - costs[order[0]]) if len(order) > 1 else np.nan
    return proposals[int(order[0])], margin


def correct_sequence(arrays, pose_weight=1.0, motion_weight=0.75, label_weight=0.10,
                     max_prediction_gap_ms=200, ambiguity_margin=0.20):
    """Return corrected copies plus provenance; source arrays stay unchanged."""
    result = {key: value.copy() for key, value in arrays.items()}
    channels = ("hand_normalized", "hand_world", "hand_valid")
    for side in ("left", "right"):
        for channel in channels:
            key = f"{side}_{channel}"
            result[f"{key}_raw"] = arrays[key].copy()
    times = arrays["timestamps_ms"].astype(float)
    pose = arrays["pose_normalized"][:, [15, 16], :2]
    shoulders = arrays["pose_normalized"][:, [11, 12], :2]
    widths = np.linalg.norm(shoulders[:, 1] - shoulders[:, 0], axis=1)
    reliable = widths[np.isfinite(widths) & (widths > 0.03)]
    default_width = float(np.median(reliable)) if len(reliable) else 0.2
    last = [None, None]
    before_last = [None, None]
    last_time = [None, None]
    changed = np.zeros(len(times), bool)
    ambiguous = np.zeros(len(times), bool)
    margins = np.full(len(times), np.nan, np.float32)
    source_labels = np.full((len(times), 2), -1, np.int8)
    for t, time in enumerate(times):
        detections = []
        labels = []
        for original_side, side in enumerate(("left", "right")):
            point = arrays[f"{side}_hand_normalized"][t, 0, :2]
            if arrays[f"{side}_hand_valid"][t] and np.isfinite(point).all():
                detections.append(point)
                labels.append(original_side)
        for side in ("left", "right"):
            for channel in channels[:2]:
                result[f"{side}_{channel}"][t] = np.nan
            result[f"{side}_hand_valid"][t] = False
        if not detections:
            continue
        predicted = []
        for side in (0, 1):
            if last[side] is None or last_time[side] is None or time - last_time[side] > max_prediction_gap_ms:
                predicted.append(None)
            elif before_last[side] is None:
                predicted.append(last[side])
            else:
                velocity = last[side] - before_last[side]
                predicted.append(last[side] + np.clip((time - last_time[side]) / 33.3, 0, 2) * velocity)
        width = float(widths[t]) if np.isfinite(widths[t]) and widths[t] > 0.03 else default_width
        assignment, margin = assign_hands(pose[t], detections, labels, predicted, width,
                                          pose_weight, motion_weight, label_weight)
        margins[t] = margin
        ambiguous[t] = margin < ambiguity_margin
        for detection_index, side_index in enumerate(assignment):
            original = ("left", "right")[labels[detection_index]]
            target = ("left", "right")[side_index]
            for channel in channels:
                result[f"{target}_{channel}"][t] = arrays[f"{original}_{channel}"][t]
            source_labels[t, side_index] = labels[detection_index]
            changed[t] |= labels[detection_index] != side_index
            before_last[side_index] = last[side_index]
            last[side_index] = detections[detection_index].copy()
            last_time[side_index] = time
    result["hand_identity_changed"] = changed
    result["hand_identity_ambiguous"] = ambiguous
    result["hand_identity_assignment_margin"] = margins
    result["hand_identity_source_label"] = source_labels
    result["hand_identity_method"] = np.array("pose_wrist_temporal_v2")
    return result
