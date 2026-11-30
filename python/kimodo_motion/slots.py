"""the before and after slots: your own animation around the kimodo clips. no hou here."""

import json

import numpy as np

SIDES = ("before", "after")
LABELS = {"before": "Before", "after": "After"}
# what kimodo itself shares between two prompts
JOIN_FRAMES = 5
KEPT = "kept"


class SlotError(ValueError):
    pass


def loads(text):
    """parse and validate, an empty string is no slots"""
    if not text or not text.strip():
        return {}
    try:
        found = json.loads(text)
    except json.JSONDecodeError as e:
        raise SlotError(f"kimodo_slots is not valid JSON: {e}") from None
    validate(found)
    return found


def dumps(found):
    validate(found)
    return json.dumps(found, sort_keys=True)


def validate(found):
    if not isinstance(found, dict) or set(found) - set(SIDES):
        raise SlotError("slots must be an object with before and after")
    for side, slot in found.items():
        ok = (
            isinstance(slot, dict)
            and isinstance(slot.get("id"), str)
            and slot["id"]
            and isinstance(slot.get("frames"), int)
            and slot["frames"] >= 1
            and isinstance(slot.get("trim"), list)
            and len(slot["trim"]) == 2
            and all(isinstance(v, int) and v >= 0 for v in slot["trim"])
            and sum(slot["trim"]) < slot["frames"]
        )
        if not ok:
            raise SlotError(f"bad {side} slot {slot!r}")


def new_slot(slot_id, frames, name="", rate=30.0, exact=False):
    return {
        "id": slot_id,
        "frames": int(frames),
        "trim": [0, 0],
        "name": name,
        "rate": float(rate),
        "exact": bool(exact),
    }


def length(found, side):
    slot = found.get(side)
    return slot["frames"] - sum(slot["trim"]) if slot else 0


def window(found, side):
    """(first, end) of a slot's shown frames in its stored motion"""
    slot = found[side]
    return slot["trim"][0], slot["frames"] - slot["trim"][1]


def clamp_trim(frames, start, end):
    """a trim that leaves at least one frame, the end's gives way first"""
    start = min(max(int(start), 0), frames - 1)
    return [start, min(max(int(end), 0), frames - 1 - start)]


def set_trim(found, side, start, end):
    slot = found[side]
    slot["trim"] = clamp_trim(slot["frames"], start, end)
    return slot["trim"]


def keep_trim(old, new):
    """after an import the trim stays if the new animation is as long as the old"""
    if old is not None and old["frames"] == new["frames"] and sum(old["trim"]):
        new["trim"] = list(old["trim"])
        return True
    return False


def locate(frame, before, clips, after):
    """(part, frame within it) of a frame of the whole timeline"""
    total = before + clips + after
    frame = min(max(frame, 0), max(total - 1, 0))
    if frame < before:
        return "before", frame
    if frame < before + clips or not after:
        return "clips", frame - before
    return "after", frame - before - clips


def sample_times(start, end, rate):
    count = max(int(round((end - start) * rate)) + 1, 1)
    return start + np.arange(count) / float(rate)


def resample(local_rots, root_positions, rate, fps=30.0):
    """a motion sampled at rate brought to fps"""
    local_rots, root_positions = np.asarray(local_rots, dtype=np.float64), np.asarray(root_positions, dtype=np.float64)
    count = len(local_rots)
    if abs(rate - fps) < 1e-6 or count < 2:
        return local_rots, root_positions
    frames = int(round((count - 1) / rate * fps)) + 1
    at = np.minimum(np.arange(frames) * (rate / fps), count - 1.0)
    low = np.minimum(np.floor(at + 1e-9).astype(int), count - 2)
    part = np.clip(at - low, 0.0, 1.0)
    rots = blend_rotations(local_rots[low], local_rots[low + 1], part[:, None])
    roots = root_positions[low] + (root_positions[low + 1] - root_positions[low]) * part[:, None]
    return rots, roots


def blend_rotations(a, b, part):
    """a turned towards b by part of the angle between them"""
    from .constraints import axis_angle_to_matrix, matrix_to_axis_angle

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    turn = matrix_to_axis_angle(np.swapaxes(a, -1, -2) @ b)
    return a @ axis_angle_to_matrix(turn * np.asarray(part, dtype=np.float64)[..., None])


def blend_pose(rots, roots, frame):
    """(local rots, root) at a frame that needn't be whole"""
    last = len(rots) - 1
    frame = min(max(float(frame), 0.0), float(last))
    whole = int(round(frame))
    if abs(frame - whole) < 1e-4:
        return rots[whole], roots[whole]
    low = min(int(np.floor(frame)), last - 1)
    part = frame - low
    return blend_rotations(rots[low], rots[low + 1], part), roots[low] + (roots[low + 1] - roots[low]) * part


def runs(prompts):
    """runs of consecutive prompts that aren't kept, one generation each"""
    out, run = [], []
    for p in prompts:
        if p.get(KEPT):
            if run:
                out.append(run)
            run = []
        else:
            run.append(p)
    if run:
        out.append(run)
    return out


def join_frames(available):
    """frames a run shares with a fixed neighbor: kimodo's five, or all it has"""
    return max(min(JOIN_FRAMES, int(available)), 0)


def over_limit(prompts, constraints, limit=20):
    """[(prompt, type, frames)] for clips with limit or more constrained frames of one type"""
    found = []
    for p in prompts:
        counts = {}
        for c in constraints:
            if c["type"] != "root2d":
                inside = sum(1 for f in c["frames"] if p["start_frame"] <= f < p["end_frame"])
                counts[c["type"]] = counts.get(c["type"], 0) + inside
        found += [(p, ctype, n) for ctype, n in counts.items() if n >= limit]
    return found
