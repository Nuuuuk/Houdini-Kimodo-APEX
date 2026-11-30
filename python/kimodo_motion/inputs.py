"""the before and after inputs: reading an animation, getting it onto soma at 30 fps, import inputs."""

import re
import uuid

import hou
import numpy as np

from . import doc, motion_node, skeleton, slots

SIDE_INDEX = {"before": 0, "after": 1}
CLIPINFO = motion_node.CLIPINFO
BONE_TOLERANCE = 1e-3
_PARENTS = np.array(skeleton.PARENTS)


class InputError(Exception):
    pass


def wired(node):
    connected = node.inputs()
    return {side: connected[i] for side, i in SIDE_INDEX.items() if i < len(connected) and connected[i] is not None}


def _said(inner):
    """a node's errors in sidefx's words, without the paths"""
    texts = []
    for error in inner.errors():
        found = re.findall(r"\(Error:\s*(.*?)\)\.?\s*(?:$|Invalid source)", error, flags=re.S)
        for text in found or [error]:
            text = " ".join(text.split())
            if text and text not in texts:
                texts.append(text)
    said = " ".join(texts)
    key = r"Characterization is missing required key (<\w+>)"
    keys = re.findall(key, said)
    if len(keys) > 1:
        said = (
            re.sub(key + r"\s*", "", said).strip() + f" Characterization is missing required keys {', '.join(keys)}"
        ).strip()
    return said if not said or said.endswith((".", "!", "?")) else said + "."


def _geometry(inner, frame):
    try:
        return inner.geometryAtFrame(frame)
    except hou.OperationInterrupted:
        raise
    except hou.Error:
        return None


def timing(node, side, geo):
    """(start, end, rate) of an input's animation, from the parms or its clipinfo"""
    label = slots.LABELS[side]
    if node.parm(f"{side}_timing").evalAsString() == "set":
        first, last = node.evalParmTuple(f"{side}_range")
        rate = node.evalParm(f"{side}_fps")
        if last < first or rate <= 0:
            raise InputError(
                f"{label}: the frame range {first} to {last} at {rate:g} fps set under Inputs is not a length."
            )
        return (first - 1) / hou.fps(), (last - 1) / hou.fps(), float(rate)
    if geo.findGlobalAttrib(CLIPINFO) is None:
        raise InputError(
            f"{label} carries no length and frame rate (it has no clipinfo). Set them under Inputs: "
            f"{label} Length and Rate, Set Here."
        )
    info = geo.attribValue(CLIPINFO)
    try:
        start, end = (float(v) for v in info["range"])
        rate = float(info["rate"])
    except (KeyError, TypeError, ValueError):
        raise InputError(
            f"{label}: its clipinfo has no range and rate. Set them under Inputs: {label} Length and Rate, Set Here."
        ) from None
    if end < start or rate <= 0:
        raise InputError(
            f"{label}: its clipinfo says {start:g} to {end:g} s at {rate:g} fps, which is not a length. Set "
            f"them under Inputs: {label} Length and Rate, Set Here."
        )
    try:
        first, last = (float(v) for v in info["source_range"])
        own = float(info["source_rate"])
    except (KeyError, TypeError, ValueError):
        own = 0.0
    if own > 0 and abs((last - first) - (end - start)) < 0.5 / own:
        rate = own
    return start, end, rate


def _own_frames(geo):
    """frames of a kimodo motion node's animation, 0 for anything else"""
    if geo.findGlobalAttrib(motion_node.FRAMES) is None:
        return 0
    return max(int(geo.attribValue(motion_node.FRAMES)), 0)


def _order(geo):
    """point numbers of the soma joints in JOINT_NAMES order, None if it isn't that skeleton"""
    if geo.findPointAttrib("name") is None:
        return None
    names = list(geo.pointStringAttribValues("name"))
    if len(names) != skeleton.NUM_JOINTS or set(names) != set(skeleton.OUTPUT_NAMES):
        return None
    return [names.index(n) for n in skeleton.OUTPUT_NAMES]


def is_soma(geo):
    """the node's own skeleton: the 77 soma joints with the output's names, not scaled"""
    order = _order(geo)
    if order is None or geo.findPointAttrib("transform") is None:
        return False
    points = np.array(geo.pointFloatAttribValues("P")).reshape(-1, 3)[order]
    rest = skeleton.rest_positions()
    lengths = np.linalg.norm(points[1:] - points[_PARENTS[1:]], axis=1)
    return bool(np.abs(lengths - np.linalg.norm(rest[1:] - rest[_PARENTS[1:]], axis=1)).max() < BONE_TOLERANCE)


def _pose(geo, order):
    world = np.array(geo.pointFloatAttribValues("transform")).reshape(-1, 3, 3)[order].transpose(0, 2, 1)
    u, _, vt = np.linalg.svd(world)
    world = u @ vt
    local = world.copy()
    local[1:] = np.einsum("jba,jbc->jac", world[_PARENTS[1:]], world[1:])
    return local, np.array(geo.pointFloatAttribValues("P")).reshape(-1, 3)[order[0]]


def read(node, side, progress=None):
    """one input as (rots, hips, facts) at 30 fps on soma, raises InputError"""
    label, source = slots.LABELS[side], wired(node).get(side)
    if source is None:
        raise InputError(f"Nothing is wired into {label}.")
    inner = node.node(f"in_{side}")
    geo = _geometry(inner, hou.frame())
    if geo is None:
        raise InputError(f"{label}: {source.name()} has an error. {_said(inner) or _said(source)}".strip())
    if len(geo.points()) == 0:
        raise InputError(f"{label}: {source.name()} has no geometry.")
    if geo.findPointAttrib("name") is None or geo.findPointAttrib("transform") is None:
        raise InputError(
            f"{label}: {source.name()} is not a KineFX skeleton (its points have no name and transform). "
            "An APEX rig or a mesh is not an input: wire in the animated skeleton."
        )
    own = _own_frames(geo) if node.parm(f"{side}_timing").evalAsString() != "set" else 0
    if own:
        frames, rate, seconds = np.arange(own) + 1.0, float(doc.FPS), (own - 1) / doc.FPS
    else:
        start, end, rate = timing(node, side, geo)
        frames, seconds = slots.sample_times(start, end, rate) * hou.fps() + 1.0, float(end - start)
    exact = is_soma(geo)
    reader = inner if exact else node.node(f"soma_{side}")
    rots, roots, order = [], [], None
    for i, frame in enumerate(frames):
        geo = _geometry(reader, round(frame) if abs(frame - round(frame)) < 1e-6 else float(frame))
        if geo is None or (not exact and reader.errors()):
            raise InputError(_why(node, side, source))
        order = order or _order(geo)
        if order is None:
            raise InputError(f"{label}: {source.name()} changes its skeleton at frame {frame:g}.")
        local, root = _pose(geo, order)
        rots.append(local)
        roots.append(root)
        if progress is not None:
            progress((i + 1) / len(frames))
    rots, roots = slots.resample(np.array(rots), np.array(roots), rate, doc.FPS)
    return rots, roots, {"name": source.name(), "rate": rate, "exact": exact, "seconds": seconds}


def _why(node, side, source):
    """why an input couldn't be converted, with what biped setup or biped retarget say"""
    label = slots.LABELS[side]
    marked = _geometry(node.node(f"in_{side}"), hou.frame())
    own = (
        marked is not None
        and marked.findPointAttrib("biped") is not None
        and marked.findPointAttrib("tpose") is not None
    )
    setup, retarget = node.node(f"setup_{side}"), node.node(f"soma_{side}")
    if not own and setup.errors():
        return (
            f"{label}: Houdini's Biped Setup could not set up {source.name()} by itself. It says: {_said(setup)} "
            f"Put a Biped Setup on {source.name()} before this node and set its mapping, or its T-pose, there."
        )
    return (
        f"{label}: Houdini's Biped Retarget could not bring {source.name()} onto the SOMA skeleton. It says: "
        f"{_said(retarget) or 'nothing'}"
    )


def _seconds(frames):
    return f"{frames / doc.FPS:.1f} s"


CONFIRM = (
    "Import the animations wired into this node?\n\nBefore and After are replaced with copies of the inputs "
    "as they are now. The Kimodo clips and their keyframes stay, and move with the Before slot's length."
)


def import_inputs(node, confirm=True):
    """copy what's wired in into the slots as one undo step, returns whether it was done"""
    sources, old = wired(node), motion_node.slots_of(node)
    if not sources and not old:
        motion_node.set_status(node, "Nothing is wired into Before or After.")
        return False
    if motion_node.is_generating(node):
        motion_node.set_status(node, "Not imported: a generation is running. Wait for it, or cancel it.")
        return False
    if confirm and hou.isUIAvailable():
        if hou.ui.displayMessage(
            CONFIRM, buttons=("Import", "Cancel"), default_choice=0, close_choice=1, title="Import Inputs"
        ):
            return False
    motion_node.settle(node)
    found, motions, notes = {}, {}, []
    try:
        for side in slots.SIDES:
            if side not in sources:
                continue
            label = slots.LABELS[side]
            with _progress(f"Importing {label}…") as progress:
                rots, roots, facts = read(node, side, progress)
            slot = slots.new_slot(uuid.uuid4().hex[:12], len(rots), facts["name"], facts["rate"], facts["exact"])
            kept = slots.keep_trim(old.get(side), slot)
            how = "as it is" if facts["exact"] else "retargeted"
            note = f"{label} {facts['name']}, {_seconds(len(rots))}, {how}"
            if kept:
                note += ", trim kept"
            elif old.get(side) and sum(old[side]["trim"]):
                note += ", trim reset (another length)"
            notes.append(note)
            found[side], motions[slot["id"]] = slot, (rots, roots)
    except InputError as e:
        _refuse(node, f"Not imported. {e}")
        return False
    except hou.OperationInterrupted:
        _refuse(node, "Not imported: the import was interrupted.")
        return False
    gone = [slots.LABELS[side] for side in slots.SIDES if side in old and side not in found]
    motion_node.write_slots(node, found, motions, "import inputs")
    text = "Imported: " + "; ".join(notes) + "." if notes else "Imported."
    if gone:
        text += f" {' and '.join(gone)} removed (nothing is wired in)."
    motion_node.set_status(node, text + " Press Generate to join the clips.")
    return True


def _refuse(node, text):
    motion_node.set_status(node, text)
    if hou.isUIAvailable():
        hou.ui.setStatusMessage(f"Kimodo Motion ({node.name()}): {text}", hou.severityType.Error)


class _progress:
    """houdini's progress window around reading an input, esc interrupts"""

    def __init__(self, text):
        self.operation = hou.InterruptableOperation(text, open_interrupt_dialog=True) if hou.isUIAvailable() else None

    def __enter__(self):
        if self.operation is None:
            return None
        self.operation.__enter__()
        return self.operation.updateProgress

    def __exit__(self, *exc):
        if self.operation is not None:
            return self.operation.__exit__(*exc)
        return False
