"""the apex constraint rig inside the asset: baking and reading poses."""

import contextlib
import uuid

import hou
import numpy as np

from . import constraints, doc, skeleton

SOURCE, BAKE, FRAME_BAKE, ANIMATE, POSE = "rig_source", "motion_on_rig", "pose_on_rig", "animate", "rig_pose"
STASH = "animation"
PATCH = "rig_patch"
RATE = "bake_rate"
TAG = "kimodo_source"
SESSION = uuid.uuid4().hex[:8]
MAX_BAKES = 8
REMOVED = "removed_paths"
EPS = 1e-5
_PARENTS = np.array(skeleton.PARENTS)
_PICKS = (lambda n: n == "animation", lambda n: n.endswith(".clip"), lambda n: n != "layer.data")


class NotReady(Exception):
    """the bake is cooking or incomplete, ask again later"""


class Interrupted(NotReady):
    pass


def _prim(geo, pick):
    for p in geo.prims():
        if pick(p.attribValue("name")):
            return p
    raise NotReady("the rig's animation is not there (yet)")


def channels(top):
    geo = top
    for pick in _PICKS:
        geo = _prim(geo, pick).getEmbeddedGeometry()
    return {p.attribValue("name"): p for p in geo.prims()}


def _edited_copy(top, edit):
    chain = [hou.Geometry(top)]
    for pick in _PICKS:
        chain.append(hou.Geometry(_prim(chain[-1], pick).getEmbeddedGeometry()))
    edit(chain[-1])
    for level in (2, 1, 0):
        _prim(chain[level], _PICKS[level]).setEmbeddedGeometry(chain[level + 1])
    return chain[0]


def stash(node):
    """the animation stored on the animate node, None until there is one"""
    geo = node.parm(STASH).eval()
    if geo is None or not any(p.attribValue("name") == "animation" for p in geo.prims()):
        return None
    return geo


class _Rig:
    def __init__(self):
        self.baking = False
        self.bases = {}
        self.writing = False


_rigs = {}


def _of(node):
    return _rigs.setdefault(node.sessionId(), _Rig())


def bases(node):
    """this session's bakes by tag, don't modify"""
    return _of(node).bases


def motion_frames(node):
    return doc.total_frames(doc.loads(node.parm("kimodo_doc").unexpandedString()))


def first(node):
    """houdini frame of kimodo frame 0"""
    return node.evalParm("motion_start") + 1


def tag_for(node, source):
    """tag of a stash built in this session for a source"""
    return f"{source}|{motion_frames(node)}|{first(node)}|{hou.fps():g}|{SESSION}"


def of_this_rate(tag):
    """was this stash built at the scene's frame rate"""
    parts = (tag or "").split("|")
    return len(parts) >= 5 and parts[-2] == f"{hou.fps():g}"


@contextlib.contextmanager
def _evaluating(node):
    """around an evaluation of the rig from here, never nested"""
    mine = _of(node)
    if mine.baking:
        raise NotReady("the rig is being evaluated")
    mine.baking = True
    try:
        yield
    finally:
        mine.baking = False


def _cooked(node, name):
    inner = node.node(name)
    if abs(node.evalParm(RATE) - hou.fps()) > 1e-6:
        with hou.undos.disabler():
            node.parm(RATE).set(hou.fps())
    with _evaluating(node):
        try:
            geo = inner.geometry()
        except hou.OperationInterrupted:
            raise Interrupted("converting was interrupted") from None
        except hou.OperationFailed as e:
            if "interrupted" in str(e).lower():
                raise Interrupted("converting was interrupted") from None
            raise NotReady(f"the bake failed: {e}") from None
    if any("interrupted" in error.lower() for error in inner.errors()):
        raise Interrupted("converting was interrupted")
    if geo is None:
        raise NotReady("the bake has no output")
    return geo


def table(top, frames, start=1):
    found = channels(top)
    names = sorted(found)
    values = np.empty((len(names), frames))
    for i, name in enumerate(names):
        prim = found[name]
        keys = prim.keyFrames()
        if len(keys) == frames and keys[0] == float(start) and keys[-1] == float(start + frames - 1):
            values[i] = prim.keyValues()
        else:
            values[i] = [prim.eval(float(hf)) for hf in range(start, start + frames)]
    return names, values


def base(node, source):
    """the bake of the motion rig_result names"""
    tag = tag_for(node, source)
    kept = bases(node)
    if tag in kept:
        return kept[tag]
    top = hou.Geometry(_cooked(node, BAKE))
    top.deletePrims([p for p in top.prims() if p.attribValue("name") != "animation"])
    frames, start = motion_frames(node), first(node)
    found = channels(top)

    def baked(prim):
        keys = np.asarray(prim.keyFrames())
        return int(((keys >= start - 0.5) & (keys < start + frames - 0.5)).sum())

    if not found or any(baked(prim) != frames for prim in found.values()):
        raise NotReady("the bake does not have a key on every frame")
    if len(kept) >= MAX_BAKES:
        kept.pop(next(iter(kept)))
    kept[tag] = (top, *table(top, frames, first(node)))
    return kept[tag]


def has_base(node, source):
    return tag_for(node, source) in bases(node)


def bake_seconds(node, frames):
    """rough bake time for this many frames"""
    return frames * 0.012 + (0.0 if bases(node) else 0.9)


def frame_keys(node, frames):
    """{frame: {channel: value}} baked for single frames"""
    frames, out, start = sorted(frames), {}, first(node)
    runs = [[f, f] for i, f in enumerate(frames) if i == 0 or f != frames[i - 1] + 1]
    for run in runs:
        while run[1] + 1 in frames:
            run[1] += 1
    for begin, end in runs:
        with hou.undos.disabler():
            node.parmTuple(PATCH).set((begin + start, end + start))
        for name, prim in channels(_cooked(node, FRAME_BAKE)).items():
            at, values = np.array(prim.keyFrames()), prim.keyValues()
            for frame in range(begin, end + 1):
                out.setdefault(frame, {})[name] = values[int(np.abs(at - (frame + start)).argmin())]
    return out


def _with_keys(top, keys, start):

    def write(geo):
        for prim in geo.prims():
            name = prim.attribValue("name")
            at = None
            for frame, values in keys.items():
                if name not in values:
                    continue
                if at is None:
                    at = np.asarray(prim.keyFrames())
                if not len(at):
                    break
                nearest = float(at[np.abs(at - (frame + start)).argmin()])
                # sidefx's bake doesn't put its keys exactly on whole frames
                if abs(nearest - (frame + start)) < 0.5:
                    prim.setKeyValue(nearest, values[name])

    return _edited_copy(top, write)


@contextlib.contextmanager
def own_write(node):
    """around a stash write from here, so only houdini's own changes get counted"""
    _of(node).writing = True
    try:
        yield
    finally:
        _of(node).writing = False


def writing(node):
    return _of(node).writing


def _set_stash(node, top, tag):
    if top.findGlobalAttrib(TAG) is None:
        top.addAttrib(hou.attribType.Global, TAG, "")
    top.setGlobalAttribValue(TAG, tag)
    with own_write(node):
        node.parm(STASH).set(top)


def relabel(node, tag):
    _set_stash(node, hou.Geometry(stash(node)), tag)


def stash_tag(node):
    top = stash(node)
    if top is None or top.findGlobalAttrib(TAG) is None:
        return None
    return top.attribValue(TAG)


def damaged(top):
    """the stash lists removed scene paths, can't be evaluated"""
    return top.findGlobalAttrib(REMOVED) is not None and len(top.attribValue(REMOVED)) > 0


def current(node, source):
    """the node has a stash this session built for this source"""
    top = stash(node)
    return top is not None and not damaged(top) and stash_tag(node) == tag_for(node, source)


def build(node, source, frames):
    """the stash for a source: its bake with the keys of these frames"""
    top = base(node, source)[0]
    keys = frame_keys(node, frames) if frames else {}
    _set_stash(node, _with_keys(top, keys, first(node)) if keys else hou.Geometry(top), tag_for(node, source))


def put_frames(node, source, baked=(), freed=()):
    """renew single frames: baked from stored poses, freed back to the bake"""
    keys = frame_keys(node, baked) if baked else {}
    if freed:
        _, names, values = base(node, source)
        keys.update({frame: dict(zip(names, values[:, frame].tolist())) for frame in freed})
    if keys:
        old = stash(node)
        _set_stash(node, _with_keys(old, keys, first(node)), old.attribValue(TAG))


def stash_table(node):
    return table(stash(node), motion_frames(node), first(node))


_TARGETS = {
    "left-hand": "L_armTarget_ik",
    "right-hand": "R_armTarget_ik",
    "left-foot": "L_legTarget_ik",
    "right-foot": "R_legTarget_ik",
}


def _control_channels(control):
    return {f"{control}_{kind}{axis}" for kind in "trs" for axis in "xyz"}


def pinned_controls(ctypes):
    """controls these constraint types pin, None for all"""
    if "fullbody" in ctypes:
        return None
    names = set()
    for ctype in ctypes:
        names |= ({skeleton.ROOT_CONTROL} if ctype == "root2d" else {_TARGETS[ctype], skeleton.ROOT_CONTROL, skeleton.COG_CONTROL})
    return names


def pasted_channels(ctype, keep_root=False):
    """channels a pasted pose sets, None for all"""
    root = {f"{skeleton.ROOT_CONTROL}_t{axis}" for axis in "xyz"}
    if ctype == "fullbody":
        return ("all but", root) if keep_root else None
    if ctype == "root2d":
        return set() if keep_root else {f"{skeleton.ROOT_CONTROL}_tx", f"{skeleton.ROOT_CONTROL}_tz"}
    return _control_channels(_TARGETS[ctype])


def keys_at(node, frame):
    at = float(frame + first(node))
    return {name: prim.eval(at) for name, prim in channels(stash(node)).items()}


def set_keys(node, frame, values):
    old = stash(node)
    tag = old.attribValue(TAG) if old.findGlobalAttrib(TAG) is not None else ""
    _set_stash(node, _with_keys(old, {frame: values}, first(node)), tag)


CONTROLS_PATH = "/soma.char/Base.rig/"


def pose_controls():
    limbs = [f"{limb}{part}_ik" for limb in skeleton.LIMBS for part in ("Target", "Polevec")]
    return {
        skeleton.ROOT_CONTROL,
        skeleton.COG_CONTROL,
        skeleton.PELVIS_CONTROL,
        *skeleton.FK_CONTROLS,
        *limbs,
        *skeleton.FINGER_SELECTORS,
    }


def selected_by_selectors():
    """hidden controls the finger selectors pick"""
    return {skeleton.FK_CONTROL[j] for joints in skeleton.FINGER_SELECTORS.values() for j in joints}


def _evaluate(node, name, frame):
    with _evaluating(node):
        try:
            geo = node.node(name).geometryAtFrame(frame + first(node))
        except hou.OperationInterrupted:
            raise NotReady("the rig's evaluation was interrupted") from None
    if geo is None or not len(geo.points()):
        errors = "; ".join(dict.fromkeys(node.node(name).errors()))
        # houdini is cooking the rig for the viewport right now
        if "recursion" in errors.lower():
            raise NotReady("the rig is being evaluated")
        if "interrupted" in errors.lower():
            raise NotReady("the rig's evaluation was interrupted")
        raise hou.Error(f"The rig has no pose at frame {frame + first(node)}: {errors or 'empty output'}")
    return pose_from_geometry(geo)


def pose(node, frame):
    """the rig's pose at a kimodo frame"""
    return _evaluate(node, POSE, frame)


def pose_from_geometry(geo):
    names = list(geo.pointStringAttribValues("name"))
    index = [names.index(n) for n in skeleton.JOINT_NAMES]
    world = np.array(geo.pointFloatAttribValues("transform")).reshape(-1, 3, 3)[index].transpose(0, 2, 1)
    points = np.array(geo.pointFloatAttribValues("P")).reshape(-1, 3)
    positions = points[index]
    for upper, mid, tip in _LIMB_INDICES:
        skeleton.solve_limb(world, positions, upper, mid, tip)
    local = world.copy()
    local[1:] = np.einsum("jba,jbc->jac", world[_PARENTS[1:]], world[1:])
    root_2d = points[names.index(skeleton.ROOT)][[0, 2]] if skeleton.ROOT in names else None
    return constraints.Pose(local, positions[0], root_2d)


_LIMB_INDICES = [tuple(skeleton.JOINT_NAMES.index(j) for j in limb) for limb in skeleton.LIMBS.values()]
