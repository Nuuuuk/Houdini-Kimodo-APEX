"""timeline edits on the node, between the ui and timeline.py."""

import copy
import json

import hou

from . import constraints, doc, motion_node, rootpath, slots, timeline


def current_doc(node):
    """the doc with the clips and settings generate would use now"""
    return motion_node.doc_from_parms(node)


def _seconds(frames):
    return f"{frames / doc.FPS:.1f} s"


def _dropped_text(dropped):
    if not dropped:
        return ""
    return f" {motion_node.plural(len(dropped), 'constraint frame')} beyond the end removed."


def _write_prompts(node, d, label, selected=None, moved=None):
    """write a doc whose clips changed, and which one is selected"""
    prompts, total = d["prompts"], doc.total_frames(d)
    ids = [p["id"] for p in prompts]
    if selected is None:
        old = motion_node.read_doc(node)
        i = motion_node.selected_prompt(node, old)
        selected = old["prompts"][i]["id"] if old["prompts"][i]["id"] in ids else ids[min(i, len(ids) - 1)]
    index = ids.index(selected)
    timeline.keep_path_ends(d, bool(node.evalParm("smooth_root_path")))
    used, old = set(motion_node.constraint_frames(d)), motion_node.raw_poses(node)
    if moved:
        old = {moved.get(f, f): p for f, p in old.items() if f in moved or f not in moved.values()}
    raw = {f: p for f, p in old.items() if f in used}
    raw.update({f: motion_node.raw_pose(motion_node.base_pose(node, f)) for f in used if f not in raw})

    def select():
        if node.evalParm("selected_prompt") != index:
            node.parm("selected_prompt").set(index)

    motion_node.write_constraints(node, d, raw, label, also=select)


def add_prompt(node):
    motion_node.settle(node)
    d = current_doc(node)
    pid = timeline.add_prompt(d, taken=motion_node.clip_spans(node))
    _write_prompts(node, d, "add prompt", selected=pid)
    motion_node.set_status(node, f"Prompt added. The motion is now {_seconds(doc.total_frames(d))}.")
    return pid


def select_prompt(node, pid):
    d = current_doc(node)
    if d["prompts"][motion_node.selected_prompt(node, d)]["id"] == pid:
        return
    with hou.undos.disabler():
        node.parm("selected_prompt").set([p["id"] for p in d["prompts"]].index(pid))


def set_prompt_text(node, pid, text):
    motion_node.settle(node)
    d = current_doc(node)
    timeline.set_prompt_text(d, pid, text)
    _write_prompts(node, d, "edit prompt")
    motion_node.set_status(node, "Prompt changed.")


def _clip_number(d, pid):
    return next(i for i, p in enumerate(d["prompts"], 1) if p["id"] == pid)


def set_kept(node, pid, on):
    """don't generate on a clip, only for one that has a motion of its length"""
    motion_node.settle(node)
    d = current_doc(node)
    prompt = next(p for p in d["prompts"] if p["id"] == pid)
    number = _clip_number(d, pid)
    if on and not motion_node.can_keep(node, prompt):
        motion_node.set_status(node, f"Clip {number} has no motion to keep yet. Generate it first.")
        return False
    if not timeline.set_kept(d, pid, on):
        return False
    _write_prompts(node, d, f"keep clip {number}" if on else f"generate clip {number} again")
    motion_node.set_status(
        node,
        f"Clip {number} keeps its motion: Generate leaves it alone, and the clips next to it join it."
        if on
        else f"Clip {number} is generated again with the next Generate.",
    )
    return True


def resize_prompt(node, pid, frames):
    motion_node.settle(node)
    d = current_doc(node)
    if next(p for p in d["prompts"] if p["id"] == pid).get(timeline.KEPT):
        motion_node.set_status(
            node,
            f"Clip {_clip_number(d, pid)} keeps its motion, and so its length. Right-click it and "
            "turn Don't Generate off to change it.",
        )
        return
    dropped = timeline.resize_prompt(d, pid, frames)
    _write_prompts(node, d, "resize prompt")
    length = next(p["end_frame"] - p["start_frame"] for p in d["prompts"] if p["id"] == pid)
    motion_node.set_status(
        node, f"Prompt is {_seconds(length)}, the motion {_seconds(doc.total_frames(d))}." + _dropped_text(dropped)
    )


def delete_prompt(node, pid):
    motion_node.settle(node)
    d = current_doc(node)
    if len(d["prompts"]) < 2:
        motion_node.set_status(node, "The last prompt cannot be deleted.")
        return
    removed, moved = timeline.delete_prompt(d, pid)
    _write_prompts(node, d, "delete prompt", moved=moved)
    gone = f" with its {motion_node.plural(len(removed), 'constraint frame')}" if removed else ""
    motion_node.set_status(node, f"Prompt deleted{gone}. The motion is now {_seconds(doc.total_frames(d))}.")


def trim_slot(node, side, start, end):
    """trim a slot from either end, one undo step"""
    found = motion_node.slots_of(node)
    if side not in found:
        return False
    old = list(found[side]["trim"])
    if slots.set_trim(found, side, start, end) == old:
        return False
    motion_node.settle(node)
    label = slots.LABELS[side]
    motion_node.write_slots(node, found, label=f"trim {label}")
    shown, frames = slots.length(found, side), found[side]["frames"]
    motion_node.set_status(
        node,
        f"{label} is {_seconds(shown)}: {shown} of its {motion_node.plural(frames, 'frame')}. Press Generate to "
        "join the clips to it.",
    )
    return True


def _span_text(node, frames):
    n = [motion_node.frame_number(node, f) for f in (frames[0], frames[-1])]
    return f"frame {n[0]}" if len(frames) == 1 else f"frames {n[0]} to {n[1]}"


def _frames_text(node, frames):
    n = [motion_node.frame_number(node, f) for f in frames]
    if len(n) == 1:
        return f"frame {n[0]}"
    if len(n) > 6:
        return f"{len(n)} frames ({n[0]} to {n[-1]})"
    return f"frames {', '.join(str(f) for f in n)}"


def _replaced_text(node, same_type=(), poses=()):
    """what an edit replaced where its markers landed"""
    text = ""
    if same_type:
        what = " and ".join(motion_node.TYPE_LABELS[t] for t in sorted({t for t, _ in same_type}))
        frames = sorted({f for _, f in same_type})
        text += f" It replaced the {what} {'constraint' if len(frames) == 1 else 'constraints'} on {_frames_text(node, frames)}."
    if poses:
        frames = sorted(poses)
        text += f" Its pose replaced the one already on {_frames_text(node, frames)}."
    return text


def move_runs(node, runs, delta):
    motion_node.settle(node)
    before = current_doc(node)
    after = copy.deepcopy(before)
    runs = [(cid, list(run)) for cid, run in runs]
    same_type = timeline.move_check(before, runs, delta)[1]
    moved = timeline.move_runs(after, runs, delta)
    if not moved:
        motion_node.set_status(node, "Not moved: " + ("it is" if len(runs) == 1 else "they are") + " at the end of the motion.")
        return {}
    mapping, whole = {}, set()
    for cid, frames in moved.items():
        mapping.update(frames)
        c = next(c for c in after["constraints"] if c["id"] == cid)
        c.pop("auto", None)
        if c["type"] == "fullbody":
            whole |= set(frames.values())
    landed = {f for frames in moved.values() for f in frames.values()}
    staying = {f for c in after["constraints"] for f in c["frames"] if c["id"] not in moved or f not in landed}
    replaced = sorted(landed & staying & whole)
    if len(runs) == 1:
        c = next(c for c in after["constraints"] if c["id"] == runs[0][0])
        where = _span_text(node, sorted(mapping.values()))
        label, text = (
            f"move {motion_node.TYPE_LABELS[c['type']]} constraint to {where}",
            f"{motion_node.TYPE_LABELS[c['type']]} constraint moved to {where}.",
        )
    else:
        label = f"move {len(runs)} markers by {delta:+d} frames"
        text = f"{len(runs)} markers moved by {delta:+d} frames."
    motion_node.edit_constraints(node, before, after, moved, label)
    motion_node.set_status(node, text + _replaced_text(node, same_type, replaced))
    return moved


def reset_runs(node, runs):
    """markers back to their poses from the last generate"""
    motion_node.settle(node)
    if not motion_node.can_reset(node):
        motion_node.set_status(node, "Nothing to reset to: press Generate first.")
        return False
    d = current_doc(node)
    frames = sorted({f for _, run in runs for f in run})
    raw = dict(motion_node.raw_poses(node))
    for f in frames:
        raw[f] = motion_node.generated_pose(node, f)
    if len(runs) == 1:
        c = next(c for c in d["constraints"] if c["id"] == runs[0][0])
        what = f"{motion_node.TYPE_LABELS[c['type']]} constraint on {_span_text(node, frames)}"
    else:
        what = f"{len(runs)} markers"
    motion_node.write_constraints(node, d, raw, f"reset {what}", frames, settled=frames)
    motion_node.set_status(node, f"Reset {what} to the last Generate.")
    return True


def clear_all(node):
    motion_node.settle(node)
    before = current_doc(node)
    count = sum(not c.get(timeline.LOCKED) for c in before["constraints"])
    smooth = bool(node.evalParm("smooth_root_path"))
    if not count and not smooth:
        motion_node.set_status(node, "There are no constraints to clear.")
        return False
    after = copy.deepcopy(before)
    after["constraints"] = []
    with hou.undos.group(motion_node.OWN_UNDO + "clear all constraints"):
        if smooth:
            node.parm("smooth_root_path").set(0)
        motion_node.edit_constraints(node, before, after, {}, "clear all constraints")
    update_root_path_guide(node)
    motion_node.set_status(
        node, f"All constraints cleared ({count})." + (" Smooth 2D Root Path is off." if smooth else "")
    )
    return True


def add_range(node, ctype, first, last):
    motion_node.settle(node)
    before = current_doc(node)
    after = copy.deepcopy(before)
    cid = timeline.add_range(after, ctype, first, last)
    frames = next(c["frames"] for c in after["constraints"] if c["id"] == cid)
    motion_node.edit_constraints(
        node, before, after, {}, f"add {motion_node.TYPE_LABELS[ctype]} range on {_span_text(node, frames)}"
    )
    motion_node.set_status(node, f"{motion_node.TYPE_LABELS[ctype]} range added on {_span_text(node, frames)}.")
    return cid


def delete_run(node, cid, run):
    motion_node.settle(node)
    before = current_doc(node)
    after = copy.deepcopy(before)
    ctype = next(c["type"] for c in after["constraints"] if c["id"] == cid)
    timeline.delete_run(after, cid, list(run))
    motion_node.edit_constraints(
        node, before, after, {}, f"delete {motion_node.TYPE_LABELS[ctype]} constraint on {_span_text(node, list(run))}"
    )
    motion_node.set_status(node, f"{motion_node.TYPE_LABELS[ctype]} constraint on {_span_text(node, list(run))} deleted.")


def delete_runs(node, runs, verb="delete"):
    runs = [(cid, list(run)) for cid, run in runs]
    if len(runs) == 1 and verb == "delete":
        delete_run(node, *runs[0])
        return True
    motion_node.settle(node)
    before = current_doc(node)
    after = copy.deepcopy(before)
    for cid, run in runs:
        if any(c["id"] == cid for c in after["constraints"]):
            timeline.delete_run(after, cid, run)
    if after["constraints"] == before["constraints"]:
        return False
    motion_node.edit_constraints(node, before, after, {}, f"{verb} {motion_node.plural(len(runs), 'marker')}")
    motion_node.set_status(node, f"{motion_node.plural(len(runs), 'marker')} {'cut' if verb == 'cut' else 'deleted'}.")
    return True


_copied_markers = []


def copy_runs(node, runs, quiet=False, slot_frames=()):
    """quiet leaves the status alone"""
    motion_node.settle(node)
    d, raw = current_doc(node), motion_node.raw_poses(node)
    found = [
        (next(c for c in d["constraints"] if c["id"] == cid), list(run))
        for cid, run in runs
        if any(c["id"] == cid for c in d["constraints"])
    ]
    own = [(f, motion_node.slot_frame_pose(node, f)) for f in sorted(slot_frames)]
    own = [(f, pose) for f, pose in own if pose is not None]
    if not found and not own:
        return 0
    first = min([run[0] for _, run in found] + [f for f, _ in own])
    _copied_markers[:] = [
        {
            "type": c["type"],
            "heading": bool(c.get("heading")),
            "frames": [f - first for f in run],
            "poses": [raw.get(f) or motion_node.raw_pose(motion_node.base_pose(node, f)) for f in run],
        }
        for c, run in found
    ]
    _copied_markers.extend(
        {
            "type": "fullbody",
            "heading": False,
            "frames": [f - first],
            "poses": [motion_node.raw_pose(constraints.Pose(local, root))],
        }
        for f, (local, root, _) in own
    )
    if not quiet:
        motion_node.set_status(
            node, f"{motion_node.plural(len(found) + len(own), 'marker')} copied. Ctrl+V pastes at the current frame."
        )
    return len(found) + len(own)


def cut_runs(node, runs):
    return copy_runs(node, runs, quiet=True) and delete_runs(node, runs, verb="cut")


def paste_runs(node, frame):
    """the earliest copied marker lands on frame, the rest keep their distance"""
    motion_node.settle(node)
    if not _copied_markers:
        motion_node.set_status(node, "Nothing copied yet: select markers and press Ctrl+C.")
        return []
    before = current_doc(node)
    after = copy.deepcopy(before)
    total = doc.total_frames(after)
    poses, pasted, dropped, replaced, whole = {}, [], 0, [], set()
    for m in _copied_markers:
        keep = [(frame + off, pose) for off, pose in zip(m["frames"], m["poses"]) if 0 <= frame + off < total]
        dropped += len(m["frames"]) - len(keep)
        if not keep:
            continue
        targets = [f for f, _ in keep]
        for c in after["constraints"]:
            if c["type"] == m["type"]:
                if not c.get(timeline.LOCKED):
                    replaced += [(m["type"], f) for f in c["frames"] if f in targets]
                c["frames"] = [f for f in c["frames"] if f not in targets]
        after["constraints"] = [c for c in after["constraints"] if c["frames"]]
        entry = {"id": timeline.new_constraint_id(after), "type": m["type"], "frames": targets}
        if m["heading"]:
            entry["heading"] = True
        after["constraints"].append(entry)
        poses[entry["id"]] = dict(keep)
        pasted.append((entry["id"], targets))
        if m["type"] == "fullbody":
            whole |= set(targets)
    if not pasted:
        motion_node.set_status(
            node,
            f"Not pasted: frame {motion_node.frame_number(node, frame)} would put every copied marker past the end of the motion.",
        )
        return []
    motion_node.edit_constraints(
        node,
        before,
        after,
        {},
        f"paste {motion_node.plural(len(pasted), 'marker')} at frame {motion_node.frame_number(node, frame)}",
        poses,
    )
    ids = {cid for cid, _ in pasted}
    landed = {f for _, frames in pasted for f in frames}
    kept = {f for c in after["constraints"] if c["id"] not in ids for f in c["frames"]}
    text = (
        f"{motion_node.plural(len(pasted), 'marker')} pasted at frame {motion_node.frame_number(node, frame)}."
        + _replaced_text(node, replaced, landed & kept & whole)
    )
    text = " ".join(t for t in (text, motion_node.limit_note(node)) if t)
    if dropped:
        text += f" {motion_node.plural(dropped, 'frame')} past the end of the motion dropped."
    motion_node.set_status(node, text)
    return pasted


def set_heading(node, runs, on):
    """constrain heading on or off for 2d root markers"""
    motion_node.settle(node)
    d = current_doc(node)
    runs = timeline.heading_runs(d, [(cid, list(run)) for cid, run in runs], on)
    frames = sorted({f for _, run in runs for f in run})
    if not frames:
        return False
    raw, types = dict(motion_node.raw_poses(node)), motion_node.types_at(d)
    for f in frames:
        pose = raw.get(f)
        if pose is None or types[f] - {"root2d"}:
            continue
        if on:
            raw[f] = {**pose, motion_node.UNHEADED: {k: v for k, v in pose.items() if k != motion_node.UNHEADED}}
        else:
            before = pose.get(motion_node.UNHEADED) or {"rot": None}
            raw[f] = {k: v for k, v in before.items() if k not in ("root", "root2d")}
            raw[f]["root"] = pose["root"] if before.get("rot") is not None else [pose["root"][0], None, pose["root"][2]]
            if "root2d" in pose:
                raw[f]["root2d"] = pose["root2d"]
    what = "2D Root heading" if len(runs) == 1 else f"{len(runs)} 2D Root headings"
    motion_node.write_constraints(node, d, raw, ("constrain " if on else "free ") + what, frames)
    who = "2D Root constraint" if len(runs) == 1 else f"{len(runs)} 2D Root markers"
    motion_node.set_status(node, f"{who}: heading constrained too." if on else f"{who}: position only.")
    return True


def change_runs(node, runs, ctype):
    motion_node.settle(node)
    before = current_doc(node)
    after = copy.deepcopy(before)
    runs = [(cid, list(run)) for cid, run in runs]
    changing = [
        (cid, run) for cid, run in runs if next(c for c in before["constraints"] if c["id"] == cid)["type"] != ctype
    ]
    replaced = timeline.change_runs(after, changing, ctype)
    if not changing:
        return False
    new = motion_node.TYPE_LABELS[ctype]
    if len(changing) == 1:
        old = motion_node.TYPE_LABELS[next(c for c in before["constraints"] if c["id"] == changing[0][0])["type"]]
        where = _span_text(node, changing[0][1])
        label, text = f"change {old} constraint on {where} to {new}", f"{old} constraint on {where} changed to {new}."
    else:
        label, text = f"change {len(changing)} markers to {new}", f"{len(changing)} markers changed to {new}."
    motion_node.edit_constraints(node, before, after, {}, label)
    motion_node.set_status(node, text + _replaced_text(node, [(ctype, f) for f in replaced]))
    return True


def set_smooth_path(node):
    """callback of smooth 2d root path"""
    on = bool(node.evalParm("smooth_root_path"))
    motion_node.settle(node)
    before = current_doc(node)
    d = copy.deepcopy(before)
    motion_node.edit_constraints(node, before, d, {}, "smooth 2D Root path " + ("on" if on else "off"))
    update_root_path_guide(node)
    own = sorted(c["frames"][0] for c in d["constraints"] if c.get(timeline.LOCKED))
    keyframes = sum(len(c["frames"]) for c in d["constraints"] if c["type"] == "root2d" and not c.get(timeline.LOCKED))
    text = (
        f"Smooth path on: one 2D Root path over the whole motion, through {motion_node.plural(keyframes, 'keyframe')}"
    )
    if len(own) == 2:
        text += " and its own waypoints on the first and last frame"
    elif own:
        text += f" and its own waypoint on the {'first' if own[0] == 0 else 'last'} frame"
    motion_node.set_status(node, text + "." if on else "Smooth path off: 2D Root keyframes are sent one by one.")


GUIDE_HEIGHT = 0.005


def update_root_path_guide(node):
    """store what the viewport draws for the smooth path"""
    parm = node.parm("root_path_guide")
    d = motion_node.read_doc(node)
    text = ""
    if node.evalParm("smooth_root_path") and any(c["type"] == "root2d" for c in d["constraints"]):
        text = json.dumps(rootpath.guide(motion_node.constraints_json(node, d)))
    if parm.unexpandedString() != text:
        with hou.undos.disabler():
            parm.set(text)


def cook_root_path(sop):
    """python sop: the smooth 2d root path on the ground"""
    text = sop.parent().parm("root_path_guide").unexpandedString()
    if not text.strip():
        return
    shapes, geo = json.loads(text), sop.geometry()

    def polyline(points):
        poly = geo.createPolygon(is_closed=False)
        for x, z in points:
            pt = geo.createPoint()
            pt.setPosition((x, GUIDE_HEIGHT, z))
            poly.addVertex(pt)

    for line in shapes["lines"]:
        polyline(line)
