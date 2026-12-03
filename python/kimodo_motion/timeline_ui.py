"""the timeline widget and the panel around it."""

import copy
import math

import hou
from PySide6 import QtCore, QtGui, QtWidgets

from . import doc, motion_node, panel_parts, rig, slots, timeline, timeline_edit

TAIL = 2 * doc.FPS
EDGE = 5
PLAYHEAD_REACH = 4

HINTS = {
    "prompts": "Prompts: click empty space to add · double-click to edit · drag the right edge for length · "
    "right-click to delete",
    "constraints": "Constraints: click to add a keyframe · Ctrl+drag for a range · click a marker to select it, "
    "Shift+click for more, drag empty space for a box · drag to move · Delete · Ctrl+C, X, V, A · "
    "right-click for more",
    "ruler": "Ruler: click or drag to set the frame · wheel pans · Shift+wheel zooms · Space plays · "
    "Left/Right step a frame",
    "slot": "Your own animation, as imported: click to go to a frame · right-click to copy its pose · drag an end "
    "to trim · Import Inputs replaces it",
    "slot_markers": "Your own animation's poses, one on every frame: click to select one, Shift+click for more, drag "
    "for a box · Ctrl+C or right-click to copy · they cannot be edited",
    "": "",
}
ZOOM_STEP, ZOOM_MIN, ZOOM_MAX = 1.25, 0.3, 8.0
COPY_KEYS = (QtCore.Qt.Key_C, QtCore.Qt.Key_X, QtCore.Qt.Key_V, QtCore.Qt.Key_A)
CLIP_RGB = (70, 120, 200)
SLOT_RGB = (104, 108, 116)
SLOT_IDS = {"before": "slot:before", "after": "slot:after"}
SLOT_TRACK = "fullbody"
PLAYHEAD_RGB = (230, 90, 60)
OUTLINE = 2.0
MOVES_KEPT = 50


def outline_width():
    return OUTLINE * panel_parts.ui_scale()


def constraints_key(constraints):
    return tuple(sorted((c["id"], tuple(c["frames"])) for c in constraints))


class Canvas(panel_parts.FontSized):
    frame_requested = QtCore.Signal(int)
    edit_requested = QtCore.Signal()
    copy_requested = QtCore.Signal(int)
    paste_requested = QtCore.Signal(str, bool)
    prompt_add_requested = QtCore.Signal()
    prompt_text_requested = QtCore.Signal(str, str)
    prompt_resize_requested = QtCore.Signal(str, int)
    prompt_delete_requested = QtCore.Signal(str)
    prompt_select_requested = QtCore.Signal(str)
    prompt_keep_requested = QtCore.Signal(str, bool)
    slot_trim_requested = QtCore.Signal(str, int, int)
    slot_copy_requested = QtCore.Signal(int)
    slot_markers_copy_requested = QtCore.Signal(object, object, bool)
    add_at_requested = QtCore.Signal(str, int)
    runs_move_requested = QtCore.Signal(object, int)
    selection_ended = QtCore.Signal()
    reset_requested = QtCore.Signal(object)
    runs_delete_requested = QtCore.Signal(object)
    markers_copy_requested = QtCore.Signal(object, bool)
    markers_cut_requested = QtCore.Signal(object)
    markers_paste_requested = QtCore.Signal(int)
    range_requested = QtCore.Signal(str, int, int)
    runs_type_requested = QtCore.Signal(object, str)
    heading_requested = QtCore.Signal(object, bool)
    play_requested = QtCore.Signal()
    step_requested = QtCore.Signal(int)
    hint_changed = QtCore.Signal(str)

    def __init__(self):
        self.prompts, self.constraints, self.total, self.frame = [], [], 5 * doc.FPS, 0
        self.changed = set()
        self.drag = None
        self.preview = None
        self.editor, self.editing = None, None
        self.selected = None
        self.marked = set()
        self.shifting = False
        self.resettable = False
        self.moves = []
        self.hint = ""
        self.zoom = 1.0
        self.smooth_path = False
        self.slots = {}
        self.origin = 0
        self.tail = 0
        self.keepable = set()
        self.slot_pictures = {}
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)

    def span(self):
        return self.origin + self.total + self.tail + TAIL

    def scale(self):
        return max(self.width() / self.span(), self.m.px_per_frame)

    def left(self, frame):
        """x where a frame's cell starts"""
        return (frame + self.origin) * self.scale()

    def frame_x(self, frame):
        """middle of the frame's cell"""
        return self.left(frame + 0.5)

    def frame_of(self, x):
        """kimodo frame at x: below 0 in the before slot, past the clips in the after slot"""
        return int(x // self.scale()) - self.origin

    def any_frame(self, x):
        """frame at x, kept inside the slots and the clips"""
        return min(max(self.frame_of(x), -self.origin), self.total + self.tail - 1)

    def apply_metrics(self):
        super().apply_metrics()
        self.setFixedHeight(self.m.tracks_h)
        self.m.px_per_frame = max(1, round(self.m.px_per_frame * self.zoom))
        self.setMinimumWidth(self.span() * self.m.px_per_frame)

    def set_state(self, prompts, frame, constraints=(), found=None):
        before = self.frame
        total = prompts[-1]["end_frame"] if prompts else 5 * doc.FPS
        constraints = list(constraints)
        found = found or {}
        if found != self.slots:
            self.slots, self.origin, self.tail = found, slots.length(found, "before"), slots.length(found, "after")
            self.update()
        if (prompts, frame, total, constraints) != (self.prompts, self.frame, self.total, self.constraints):
            self.prompts, self.frame, self.total, self.constraints = prompts, frame, total, constraints
            self.update()
        there = {(c["id"], f) for c in self.constraints for f in c["frames"]}
        if not all(m in there or self.is_slot_mark(*m) for m in self.marked):
            self.marked = {m for m in self.follow_moves() if m in there or self.is_slot_mark(*m)}
            self.update()
        self.setMinimumWidth(self.span() * self.m.px_per_frame)
        if self.frame != before:
            self.follow()

    def follow_moves(self):
        """after an undo or redo of a move the selection stays on the markers"""
        key = constraints_key(self.constraints)
        for before, after, marked_before, marked_after in reversed(self.moves):
            if key == before and self.marked == marked_after:
                return marked_before
            if key == after and self.marked == marked_before:
                return marked_after
        return self.marked

    def remember_move(self, before, marked_before):
        self.moves = (self.moves + [(before, constraints_key(self.constraints), marked_before, set(self.marked))])[
            -MOVES_KEPT:
        ]

    def set_smooth_path(self, on):
        if on != self.smooth_path:
            self.smooth_path = on
            self.update()

    def set_frame(self, frame):
        if frame != self.frame:
            self.frame = frame
            self.update()
            self.follow()

    def scroll_area(self):
        area = self.parentWidget().parentWidget() if self.parentWidget() is not None else None
        return area if isinstance(area, QtWidgets.QScrollArea) else None

    def follow(self):
        """scroll so the playhead shows, unless something is dragged"""
        area = self.scroll_area()
        if area is None or self.drag is not None:
            return
        bar, width, x = area.horizontalScrollBar(), area.viewport().width(), self.frame_x(self.frame)
        if not bar.value() + 8 <= x <= bar.value() + width - 8:
            bar.setValue(int(x - width / 2))

    def set_zoom(self, zoom, anchor_x):
        area = self.scroll_area()
        frame = anchor_x / self.scale()
        offset = anchor_x - (area.horizontalScrollBar().value() if area else 0)
        self.zoom = min(max(zoom, ZOOM_MIN), ZOOM_MAX)
        self.apply_metrics()
        if area is not None:
            self.resize(max(area.viewport().width(), self.minimumWidth()), self.height())
            area.horizontalScrollBar().setValue(int(frame * self.scale() - offset))
        self.update()

    def wheelEvent(self, event):
        delta = event.angleDelta().y() or event.angleDelta().x()
        area = self.scroll_area()
        if event.modifiers() & QtCore.Qt.ShiftModifier:
            self.set_zoom(self.zoom * ZOOM_STEP ** (delta / 120.0), event.position().x())
        elif area is not None:
            bar = area.horizontalScrollBar()
            bar.setValue(bar.value() - delta)
        event.accept()

    def busy_selecting(self):
        """a box or move is dragged, or shift is held since a shift+click"""
        if (
            self.shifting
            and hou.isUIAvailable()
            and not QtWidgets.QApplication.queryKeyboardModifiers() & QtCore.Qt.ShiftModifier
        ):
            self.shifting = False
        return self.drag is not None or self.shifting

    def keyReleaseEvent(self, event):
        if event.key() == QtCore.Qt.Key_Shift:
            self.shifting = False
            self.selection_ended.emit()
        super().keyReleaseEvent(event)

    def timeline_key(self, event):
        """keys the timeline handles itself while it has focus"""
        if event.key() in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
            return not event.modifiers()
        return event.key() in COPY_KEYS and event.modifiers() == QtCore.Qt.ControlModifier

    def event(self, event):
        if event.type() == QtCore.QEvent.ShortcutOverride and self.timeline_key(event):
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if self.timeline_key(event):
            selected = [(c["id"], run) for c, run in self.marked_runs()]
            if event.key() == QtCore.Qt.Key_Delete and selected:
                self.runs_delete_requested.emit(selected)
            elif event.key() == QtCore.Qt.Key_C and (selected or self.slot_marked()):
                self.copy_markers(selected, self.slot_marked())
            elif event.key() == QtCore.Qt.Key_X and selected:
                self.copy_one_pose(selected)
                self.markers_cut_requested.emit(selected)
            elif event.key() == QtCore.Qt.Key_V:
                self.markers_paste_requested.emit(self.frame)
            elif event.key() == QtCore.Qt.Key_A:
                self.marked = {(c["id"], f) for c in self.markers() for f in c["frames"]}
                self.update()
        elif event.key() == QtCore.Qt.Key_Space:
            self.play_requested.emit()
        elif event.key() in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right):
            self.step_requested.emit(-1 if event.key() == QtCore.Qt.Key_Left else 1)
        else:
            super().keyPressEvent(event)

    def copy_one_pose(self, ids, slot_frames=()):
        if len(ids) == 1 and len(ids[0][1]) == 1 and not slot_frames:
            self.copy_requested.emit(ids[0][1][0])
        elif not ids and len(slot_frames) == 1:
            self.slot_copy_requested.emit(slot_frames[0])

    def copy_markers(self, ids, slot_frames=()):
        self.copy_one_pose(ids, slot_frames)
        if slot_frames:
            self.slot_markers_copy_requested.emit(ids, list(slot_frames), False)
        else:
            self.markers_copy_requested.emit(ids, False)

    def markers(self):
        """all constraints but the end waypoints smooth path keeps"""
        return [c for c in self.constraints if not c.get(timeline.LOCKED)]

    def row_at(self, pos):
        """-1 ruler, 0 clips, 1.. tracks, None below"""
        row = (pos.y() - self.m.ruler_h) // self.m.row_h if pos.y() >= self.m.ruler_h else -1
        return row if row < len(panel_parts.TRACKS) else None

    def shown_prompts(self):
        return self.preview if self.preview is not None else self.prompts

    def prompt_rect(self, pr):
        x0, x1 = int(self.left(pr["start_frame"])), int(self.left(pr["end_frame"]))
        return QtCore.QRect(x0 + 1, self.m.ruler_h + 2, x1 - x0 - 2, self.m.row_h - 5)

    def prompt_at(self, pos):
        shown = self.shown_prompts()
        for pr in shown:
            off = pos.x() - self.left(pr["end_frame"])
            if abs(off) <= EDGE and not (self.tail and pr is shown[-1] and off >= 0):
                return pr, True
        for pr in shown:
            if self.left(pr["start_frame"]) <= pos.x() < self.left(pr["end_frame"]):
                return pr, False
        return None, False

    def frame_at(self, x):
        return min(max(self.frame_of(x), 0), self.total - 1)

    def slot_frames(self, side, trim=None):
        """(first, end) of a slot in kimodo frames, with trim: as it would be"""
        first, end = (-self.origin, 0) if side == "before" else (self.total, self.total + self.tail)
        if trim is not None:
            old = self.slots[side]["trim"]
            first, end = first + trim[0] - old[0], end - (trim[1] - old[1])
        return first, end

    def slot_rect(self, side, trim=None):
        first, end = self.slot_frames(side, trim)
        x0, x1 = int(self.left(first)), int(self.left(end))
        return QtCore.QRect(x0 + 1, self.m.ruler_h + 2, x1 - x0 - 2, self.m.row_h - 5)

    def slot_at(self, pos):
        """(side, 'start' / 'end' / '') of the slot under a point"""
        for side in slots.SIDES:
            if side not in self.slots:
                continue
            first, end = self.slot_frames(side)
            x0, x1 = self.left(first), self.left(end)
            d0, d1 = pos.x() - x0, pos.x() - x1
            at_start = 0 <= d0 <= EDGE if side == "after" else abs(d0) <= EDGE
            at_end = -EDGE <= d1 <= 2 if side == "before" else abs(d1) <= EDGE
            if at_start and at_end:
                return side, "start" if abs(d0) < abs(d1) else "end"
            if at_start or at_end:
                return side, "start" if at_start else "end"
            if x0 <= pos.x() < x1:
                return side, ""
        return None, ""

    def on_slot(self, x):
        return (
            bool(self.slots)
            and not 0 <= self.frame_of(x) < self.total
            and -self.origin <= self.frame_of(x) < self.total + self.tail
        )

    def slot_id(self, frame):
        """what a slot marker is selected as"""
        return SLOT_IDS["before" if frame < 0 else "after"]

    def is_slot_mark(self, cid, frame):
        side = next((s for s, i in SLOT_IDS.items() if i == cid), None)
        if side is None or side not in self.slots:
            return False
        first, end = self.slot_frames(side)
        return first <= frame < end

    def slot_marked(self):
        ids = set(SLOT_IDS.values())
        return sorted(f for cid, f in self.marked if cid in ids)

    def slot_marker_at(self, pos):
        """frame of the slot marker under a point, None elsewhere"""
        if self.row_at(pos) != panel_parts.TRACK_TYPES.index(SLOT_TRACK) + 1 or not self.on_slot(pos.x()):
            return None
        return self.frame_of(pos.x())

    def slot_marks_in(self, rect):
        """{(slot id, frame)} a selection box takes"""
        y, size = self.track_y(SLOT_TRACK), max(self.m.row_h // 2 - 2, 4)
        if not self.slots or rect.bottom() < y - size or rect.top() > y + size:
            return set()
        lo, hi = self.frame_of(rect.left()), self.frame_of(rect.right())
        found = set()
        for side in self.slots:
            first, end = self.slot_frames(side)
            found |= {(SLOT_IDS[side], f) for f in range(max(first, lo), min(end - 1, hi) + 1)}
        return found

    def press_under_slot(self, event, pos):
        """tracks under a slot take no keys, the slot's own markers only select and copy"""
        frame = self.slot_marker_at(pos)
        if event.button() == QtCore.Qt.RightButton and frame is not None:
            self.slot_marker_menu(event, frame)
        elif event.button() == QtCore.Qt.LeftButton:
            self.drag = {
                "kind": "pick",
                "frame": frame,
                "start": pos,
                "shift": bool(event.modifiers() & QtCore.Qt.ShiftModifier),
            }
            self.update()

    def slot_marker_menu(self, event, frame):
        menu = QtWidgets.QMenu(self)
        selected = (self.slot_id(frame), frame) in self.marked
        action = menu.addAction("Copy Selected Poses" if selected else "Copy Pose")
        if menu.exec(event.globalPosition().toPoint()) is not action:
            return
        if selected:
            self.copy_markers([(c["id"], run) for c, run in self.marked_runs()], self.slot_marked())
        else:
            self.slot_copy_requested.emit(frame)
            self.slot_markers_copy_requested.emit([], [frame], True)

    def run_at(self, pos):
        """(constraint, run) under a point, keyframes win over ranges"""
        row = self.row_at(pos)
        if not row or row < 1:
            return None, None
        ctype, scale = panel_parts.TRACK_TYPES[row - 1], self.scale()
        reach = max(self.m.row_h // 2, 6)
        found = None
        for c in self.markers():
            if c["type"] != ctype:
                continue
            for run in timeline.runs(c["frames"]):
                if len(run) == 1 and abs(pos.x() - self.frame_x(run[0])) <= reach:
                    return c, run
                if len(run) > 1 and self.left(run[0]) - 2 <= pos.x() <= self.left(run[-1] + 1) + 2:
                    found = c, run
        return found or (None, None)

    def is_marked(self, c, run):
        return any((c["id"], f) in self.marked for f in run)

    def can_reset(self, runs):
        return self.resettable and any(self.is_changed(c, run) for c, run in runs)

    def is_changed(self, c, run):
        """differs from what the shown result was made with"""
        return any((c["type"], f) in self.changed for f in run)

    def marked_runs(self):
        return [(c, run) for c in self.markers() for run in timeline.runs(c["frames"]) if self.is_marked(c, run)]

    def marker_rect(self, ctype, run):
        scale, y, size = self.scale(), self.track_y(ctype), max(self.m.row_h // 2 - 2, 4)
        if len(run) > 1:
            return QtCore.QRectF(self.left(run[0]), y - size / 2, len(run) * scale, size)
        return QtCore.QRectF(self.frame_x(run[0]) - size, y - size, 2 * size, 2 * size)

    def runs_in(self, rect):
        return {
            (c["id"], f)
            for c in self.markers()
            for run in timeline.runs(c["frames"])
            if self.marker_rect(c["type"], run).intersects(rect)
            for f in run
        }

    def moved_marks(self, runs, delta):
        moving = {(cid, f) for cid, run in runs for f in run}
        return {(cid, f + delta) if (cid, f) in moving else (cid, f) for cid, f in self.marked}

    def on_playhead(self, pos):
        """on the current frame's line with nothing else under it"""
        row = self.row_at(pos)
        if abs(pos.x() - self.frame_x(self.frame)) > PLAYHEAD_REACH or row is None or row == -1:
            return False
        return (
            self.prompt_at(pos)[0] is None
            if row == 0
            else self.run_at(pos)[0] is None and self.slot_marker_at(pos) is None
        )

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        self.setFocus()
        row = self.row_at(pos)
        self.shifting = bool(event.modifiers() & QtCore.Qt.ShiftModifier)
        if event.button() == QtCore.Qt.LeftButton and not event.modifiers() and self.on_playhead(pos):
            self.drag = {
                "kind": "playhead",
                "type": panel_parts.TRACK_TYPES[row - 1] if row >= 1 else None,
                "frame": self.frame,
                "x": pos.x(),
                "moved": False,
            }
            return
        if row and row >= 1:
            return self.press_track(event, pos, panel_parts.TRACK_TYPES[row - 1])
        if row == -1 and event.button() == QtCore.Qt.LeftButton:
            self.drag = {"kind": "scrub"}
            self.frame_requested.emit(self.any_frame(pos.x()))
        if row != 0:
            return
        pr, edge = self.prompt_at(pos)
        side, end = self.slot_at(pos) if pr is None else (None, "")
        if side is not None:
            return self.press_slot(event, pos, side, end)
        if event.button() == QtCore.Qt.RightButton and pr is not None:
            menu = QtWidgets.QMenu(self)
            edit = menu.addAction("Edit Text")
            keep = menu.addAction("Don't Generate")
            keep.setCheckable(True)
            keep.setChecked(bool(pr.get(timeline.KEPT)))
            keep.setEnabled(bool(pr.get(timeline.KEPT)) or pr["id"] in self.keepable)
            delete = menu.addAction("Delete")
            delete.setEnabled(len(self.prompts) > 1)
            chosen = menu.exec(event.globalPosition().toPoint())
            if chosen is edit:
                self.edit_text(pr["id"])
            elif chosen is keep:
                self.prompt_keep_requested.emit(pr["id"], not pr.get(timeline.KEPT))
            elif chosen is delete:
                self.prompt_delete_requested.emit(pr["id"])
        elif event.button() == QtCore.Qt.LeftButton:
            if edge:
                self.drag = {
                    "kind": "resize",
                    "id": pr["id"],
                    "start": pr["start_frame"],
                    "frames": pr["end_frame"] - pr["start_frame"],
                }
            elif pr is None:
                self.drag = {"kind": "add"}
            elif pr["id"] != self.selected:
                self.prompt_select_requested.emit(pr["id"])

    def press_slot(self, event, pos, side, end):
        """drag an end to trim, click goes to the frame, right-click copies its pose"""
        frame = self.any_frame(pos.x())
        if event.button() == QtCore.Qt.RightButton:
            menu = QtWidgets.QMenu(self)
            copy_pose = menu.addAction(f"Copy Pose of Frame {frame + 1 + self.origin}")
            if menu.exec(event.globalPosition().toPoint()) is copy_pose:
                self.slot_copy_requested.emit(frame)
        elif event.button() == QtCore.Qt.LeftButton and end:
            trim = list(self.slots[side]["trim"])
            self.drag = {"kind": "trim", "side": side, "end": end, "x": pos.x(), "from": trim, "trim": trim}
        elif event.button() == QtCore.Qt.LeftButton:
            self.frame_requested.emit(frame)

    def drag_trim(self, drag, pos):
        """the trim a dragged slot end would give"""
        slot, moved = self.slots[drag["side"]], round((pos.x() - drag["x"]) / self.scale())
        start, end = drag["from"]
        if drag["end"] == "start":
            start, end = min(max(start + moved, 0), slot["frames"] - 1 - end), end
        else:
            end = min(max(end - moved, 0), slot["frames"] - 1 - start)
        drag["trim"] = [start, end]
        shown = slot["frames"] - start - end
        self.set_hint(f"{slots.LABELS[drag['side']]}: {shown / doc.FPS:.1f} s, {shown} of its {slot['frames']} frames")
        self.update()

    def marker_menu(self, event, c, run, ctype):
        selected = c is not None and self.is_marked(c, run)
        targets = self.marked_runs() if selected else [(c, run)] if c is not None else []
        ids = [(m["id"], r) for m, r in targets]
        menu, actions = QtWidgets.QMenu(self), {}

        def add(text, call, enabled=True, checked=None):
            action = menu.addAction(text)
            action.setEnabled(enabled)
            if checked is not None:
                action.setCheckable(True)
                action.setChecked(checked)
            actions[action] = call

        if selected:
            add("Copy Selected Poses", lambda: self.copy_markers(ids, self.slot_marked()))
        elif c is not None:
            x = event.position().x() / self.scale() - 0.5 - self.origin
            frame = min(run, key=lambda f: abs(f - x))
            add("Copy Pose", lambda: (self.copy_requested.emit(frame), self.markers_copy_requested.emit(ids, True)))
        for text, keep_root in panel_parts.paste_entries(ctype, self.frame + self.origin):
            add(
                text,
                lambda keep_root=keep_root: self.paste_requested.emit(ctype, keep_root),
                motion_node.has_copied_pose(),
            )
        if c is not None:
            menu.addSeparator()
            add("Delete Selected" if selected else "Delete", lambda: self.runs_delete_requested.emit(ids))
            add(
                "Reset Selected" if selected else "Reset Constraint",
                lambda: self.reset_requested.emit(ids),
                self.can_reset(targets),
            )
            menu.addSeparator()
            for i, t in enumerate(panel_parts.TRACK_TYPES):
                if any(m["type"] != t for m, _ in targets):
                    name = panel_parts.TRACKS[i + 1]
                    add(
                        f"Change Selected to {name}" if selected else f"Change to {name}",
                        lambda t=t: self.runs_type_requested.emit(ids, t),
                    )
            if ctype == "root2d":
                roots = [(m, r) for m, r in targets if m["type"] == "root2d"]
                held = all(m.get("heading") for m, _ in roots)
                menu.addSeparator()
                add(
                    "Constrain Selected Headings" if selected else "Constrain Heading",
                    lambda: self.heading_requested.emit([(m["id"], r) for m, r in roots], not held),
                    checked=held,
                )
        chosen = menu.exec(event.globalPosition().toPoint())
        if chosen in actions:
            actions[chosen]()

    def press_track(self, event, pos, ctype):
        if self.on_slot(pos.x()):
            return self.press_under_slot(event, pos)
        c, run = self.run_at(pos)
        if event.button() == QtCore.Qt.RightButton:
            self.marker_menu(event, c, run, ctype)
        elif event.button() == QtCore.Qt.LeftButton:
            frame = self.frame_at(pos.x())
            shift = bool(event.modifiers() & QtCore.Qt.ShiftModifier)
            if event.modifiers() & QtCore.Qt.ControlModifier:
                start = run[0] if run is not None and len(run) == 1 else frame
                self.drag = {"kind": "range", "type": ctype, "first": start, "last": frame}
            elif c is not None:
                self.drag = {
                    "kind": "move",
                    "c": c,
                    "run": run,
                    "x": pos.x(),
                    "delta": 0,
                    "moved": False,
                    "shift": shift,
                    "runs": [(c, run)],
                }
            else:
                self.drag = {"kind": "key", "type": ctype, "frame": frame, "start": pos, "shift": shift}
            self.update()

    def drag_track(self, drag, pos):
        if drag["kind"] == "range":
            drag["last"] = self.frame_at(pos.x())
            lo, hi = sorted((drag["first"], drag["last"]))
            self.set_hint(f"Range: frames {lo + 1 + self.origin} to {hi + 1 + self.origin}")
        elif drag["kind"] == "box":
            drag["end"] = pos
            box = QtCore.QRectF(QtCore.QRect(drag["start"], pos).normalized())
            self.marked = drag["base"] | self.runs_in(box) | self.slot_marks_in(box)
            count = len(self.marked_runs()) + len(self.slot_marked())
            self.set_hint(f"Select: {count} marker{'' if count == 1 else 's'}")
        else:
            if not drag["moved"] and abs(pos.x() - drag["x"]) > 3:
                drag["moved"] = True
                if self.is_marked(drag["c"], drag["run"]):
                    drag["runs"] = self.marked_runs()
                else:
                    self.marked = {(drag["c"]["id"], f) for f in drag["run"]}
            if not drag["moved"]:
                return
            runs = [(c["id"], run) for c, run in drag["runs"]]
            shown = {"prompts": self.prompts, "constraints": self.constraints}
            delta, replaced = timeline.move_check(shown, runs, round((pos.x() - drag["x"]) / self.scale()))
            drag["delta"] = delta
            where = (
                f"Move to frame {drag['run'][0] + delta + 1 + self.origin}"
                if len(runs) == 1
                else f"Move {len(runs)} markers by {delta:+d} frames"
            )
            self.set_hint(where + (f": replaces {len(replaced)} of the same type there" if replaced else ""))
        self.update()

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        drag = self.drag
        if (
            drag is not None
            and drag["kind"] in ("key", "pick")
            and (pos - drag["start"]).manhattanLength() >= QtWidgets.QApplication.startDragDistance()
        ):
            drag.update(kind="box", base=set(self.marked) if drag["shift"] else set())
            self.drag_track(drag, pos)
        elif drag is not None and drag["kind"] in ("range", "move", "box"):
            self.drag_track(drag, pos)
        elif drag is not None and drag["kind"] == "scrub":
            self.frame_requested.emit(self.any_frame(pos.x()))
        elif drag is not None and drag["kind"] == "playhead":
            drag["moved"] = drag["moved"] or abs(pos.x() - drag["x"]) > 3
            if drag["moved"]:
                self.frame_requested.emit(self.any_frame(pos.x()))
        elif drag is not None and drag["kind"] == "trim":
            self.drag_trim(drag, pos)
        elif drag is None:
            row = self.row_at(pos)
            edge = row == 0 and self.prompt_at(pos)[1]
            side, end = self.slot_at(pos) if row == 0 and self.prompt_at(pos)[0] is None else (None, "")
            self.setCursor(QtCore.Qt.SizeHorCursor if edge or end or self.on_playhead(pos) else QtCore.Qt.ArrowCursor)
            under = row is not None and row >= 1 and self.on_slot(pos.x())
            own = under and self.slot_marker_at(pos) is not None
            self.set_hint(
                "slot_markers"
                if own
                else "slot"
                if side or under
                else "prompts"
                if row == 0
                else "ruler"
                if row == -1
                else "constraints"
                if row
                else ""
            )
        elif drag["kind"] == "resize":
            frames = timeline.clamp_prompt_frames(round(pos.x() / self.scale()) - self.origin - drag["start"])
            shown = {"prompts": copy.deepcopy(self.prompts), "constraints": []}
            timeline.resize_prompt(shown, drag["id"], frames)
            drag["frames"], self.preview = frames, shown["prompts"]
            self.set_hint(f"{frames / doc.FPS:.1f} s")
            self.update()

    def mouseReleaseEvent(self, event):
        drag, self.drag, self.preview = self.drag, None, None
        if drag is None:
            return
        pos = event.position().toPoint()
        if drag["kind"] == "resize":
            before = next(p["end_frame"] - p["start_frame"] for p in self.prompts if p["id"] == drag["id"])
            if drag["frames"] != before:
                self.prompt_resize_requested.emit(drag["id"], drag["frames"])
        elif drag["kind"] == "trim":
            if drag["trim"] != drag["from"]:
                self.slot_trim_requested.emit(drag["side"], *drag["trim"])
        elif drag["kind"] == "playhead" and not drag["moved"] and drag["type"] is not None:
            self.marked = set()
            self.add_at_requested.emit(drag["type"], drag["frame"])
        elif drag["kind"] == "add" and self.row_at(pos) == 0 and self.prompt_at(pos)[0] is None:
            self.prompt_add_requested.emit()
        elif drag["kind"] == "box":
            pass
        elif drag["kind"] == "pick":
            mark = None if drag["frame"] is None else (self.slot_id(drag["frame"]), drag["frame"])
            if mark is None:
                self.marked = self.marked if drag["shift"] else set()
            elif drag["shift"]:
                self.marked = self.marked ^ {mark}
            else:
                self.marked = {mark}
                self.frame_requested.emit(drag["frame"])
        elif drag["kind"] == "key" or (drag["kind"] == "range" and drag["first"] == drag["last"]):
            self.marked = set()
            self.add_at_requested.emit(drag["type"], drag["frame"] if drag["kind"] == "key" else drag["first"])
        elif drag["kind"] == "range":
            self.marked = set()
            self.range_requested.emit(drag["type"], drag["first"], drag["last"])
        elif drag["kind"] == "move" and not drag["moved"] and drag["shift"]:
            on = not self.is_marked(drag["c"], drag["run"])
            pairs = {(drag["c"]["id"], f) for f in drag["run"]}
            self.marked = self.marked | pairs if on else self.marked - pairs
        elif drag["kind"] == "move" and not drag["moved"]:
            self.marked = {(drag["c"]["id"], f) for f in drag["run"]}
            x = pos.x() / self.scale() - 0.5 - self.origin
            self.frame_requested.emit(min(drag["run"], key=lambda f: abs(f - x)))
        elif drag["kind"] == "move" and drag["delta"]:
            self.runs_move_requested.emit([(c["id"], run) for c, run in drag["runs"]], drag["delta"])
        self.update()
        self.mouseMoveEvent(event)
        if not self.shifting:
            self.selection_ended.emit()

    def mouseDoubleClickEvent(self, event):
        pos = event.position().toPoint()
        row = self.row_at(pos)
        pr, edge = self.prompt_at(pos) if row == 0 else (None, False)
        if pr is not None and not edge:
            self.edit_text(pr["id"])
        elif row and row >= 1 and event.button() == QtCore.Qt.LeftButton:
            if self.run_at(pos)[0] is not None:
                self.edit_requested.emit()

    def leaveEvent(self, event):
        self.set_hint("")

    def set_hint(self, key):
        text = HINTS.get(key, key)
        if text != self.hint:
            self.hint = text
            self.hint_changed.emit(text)

    def edit_text(self, pid):
        self.close_editor()
        pr = next((p for p in self.prompts if p["id"] == pid), None)
        if pr is None:
            return
        editor = QtWidgets.QLineEdit(pr["text"], self)
        editor.setGeometry(self.prompt_rect(pr).adjusted(0, -2, 0, 2))
        editor.selectAll()
        editor.installEventFilter(self)
        editor.editingFinished.connect(lambda: self.finish_edit(pid))
        editor.show()
        editor.setFocus()
        self.editor, self.editing = editor, pid
        QtWidgets.QApplication.instance().installEventFilter(self)

    def finish_edit(self, pid):
        editor = self.editor
        if editor is None:
            return
        text = editor.text().strip()
        self.close_editor()
        old = next((p["text"] for p in self.prompts if p["id"] == pid), None)
        if text and old is not None and text != old:
            self.prompt_text_requested.emit(pid, text)

    def close_editor(self):
        editor, self.editor = self.editor, None
        QtWidgets.QApplication.instance().removeEventFilter(self)
        if editor is not None:
            editor.hide()
            editor.deleteLater()

    def eventFilter(self, obj, event):
        if (
            self.editor is not None
            and event.type() == QtCore.QEvent.MouseButtonPress
            and isinstance(obj, QtWidgets.QWidget)
            and obj is not self.editor
            and not self.editor.isAncestorOf(obj)
        ):
            self.finish_edit(self.editing)
        if obj is self.editor and event.type() in (QtCore.QEvent.KeyPress, QtCore.QEvent.ShortcutOverride):
            key = event.key()
            if key in (QtCore.Qt.Key_Escape, QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                if event.type() == QtCore.QEvent.KeyPress:
                    self.finish_edit(self.editing) if key != QtCore.Qt.Key_Escape else self.close_editor()
                event.accept()
                return True
        return super().eventFilter(obj, event)

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        look = panel_parts.Look(self.palette())
        ruler_h, row_h, scale = self.m.ruler_h, self.m.row_h, self.scale()
        prompts = self.shown_prompts()
        end_x = int(self.left((prompts[-1]["end_frame"] if prompts else self.total) + self.tail))
        p.fillRect(self.rect(), look.line)
        p.fillRect(0, 0, self.width(), ruler_h - 1, look.ruler)
        for i in range(len(panel_parts.TRACKS)):
            p.fillRect(0, ruler_h + i * row_h, self.width(), row_h - 1, look.row_alt if i % 2 else look.row)
        self.paint_ruler(p, look, end_x)
        p.fillRect(end_x, 0, self.width() - end_x, self.height(), look.beyond)
        x = int(self.frame_x(self.frame))
        p.setPen(QtGui.QPen(QtGui.QColor(*PLAYHEAD_RGB), 2))
        p.drawLine(x, ruler_h, x, self.height())
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        for side in slots.SIDES:
            if side in self.slots:
                self.paint_slot(p, look, side)
                self.paint_slot_markers(p, side, event.rect())
        for pr in prompts:
            self.paint_prompt(p, look, pr)
        waypoints = sorted(f for c in self.constraints if c["type"] == "root2d" for f in c["frames"])
        if self.smooth_path and len(waypoints) > 1:
            self.paint_constraint(p, {"type": "root2d"}, list(range(waypoints[0], waypoints[-1] + 1)), 70)
        drag = self.drag or {"kind": ""}
        moving = ({(c["id"], f) for c, run in drag["runs"] for f in run} if drag["kind"] == "move" and drag["moved"] else set())
        for c in self.markers():
            staying = [f for f in c["frames"] if (c["id"], f) not in moving]
            for run in timeline.runs(staying):
                self.paint_constraint(p, c, run, marked=self.is_marked(c, run), changed=self.is_changed(c, run))
            landing = [f + drag["delta"] for f in c["frames"] if (c["id"], f) in moving]
            for run in timeline.runs(landing):
                self.paint_constraint(
                    p,
                    c,
                    run,
                    marked=self.is_marked(c, [f - drag["delta"] for f in run]),
                    changed=bool(drag["delta"]) or self.is_changed(c, [f - drag["delta"] for f in run]),
                )
        if drag["kind"] == "range":
            lo, hi = sorted((drag["first"], drag["last"]))
            self.paint_constraint(p, {"type": drag["type"]}, list(range(lo, hi + 1)), 150)
        if drag["kind"] == "box":
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 170), 1))
            p.setBrush(QtGui.QColor(255, 255, 255, 30))
            p.drawRect(QtCore.QRectF(QtCore.QRect(drag["start"], drag["end"]).normalized()))
        self.paint_playhead(p, x)
        p.end()

    def paint_ruler(self, p, look, end_x):
        ruler_h, scale = self.m.ruler_h, self.scale()
        label_w = p.fontMetrics().horizontalAdvance("00s") + 8
        step = next(s for s in (1, 2, 5, 10, 30, 60) if s * doc.FPS * scale >= label_w or s == 60)
        minor = next(n for n in (5, 10, 15, doc.FPS) if n * scale >= 5 or n == doc.FPS)
        for frame in range(0, self.span() + 1, minor):
            x = int(self.frame_x(frame - self.origin))
            if x > end_x:
                break
            second, rest = divmod(frame, doc.FPS)
            labeled = rest == 0 and second % step == 0
            p.setPen(look.dim)
            p.drawLine(x, ruler_h - (7 if labeled else 5 if rest == 0 else 3), x, ruler_h - 2)
            if labeled:
                p.setPen(look.grid)
                p.drawLine(x, ruler_h, x, self.height())
                p.setPen(look.text)
                p.drawText(x + 4, ruler_h - 6, f"{second}s")

    def paint_playhead(self, p, x):
        h = float(self.m.ruler_h)
        half, top, shoulder = max(round(h * 0.28), 4), 1.0, h * 0.55
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(*PLAYHEAD_RGB))
        p.drawPolygon(
            QtGui.QPolygonF(
                [
                    QtCore.QPointF(x - half, top),
                    QtCore.QPointF(x + half, top),
                    QtCore.QPointF(x + half, shoulder),
                    QtCore.QPointF(x, h - 1.0),
                    QtCore.QPointF(x - half, shoulder),
                ]
            )
        )

    def paint_slot(self, p, look, side):
        """a gray block with a trim strip at each end, the tracks under it hatched"""
        drag = (
            self.drag if self.drag is not None and self.drag["kind"] == "trim" and self.drag["side"] == side else None
        )
        slot = self.slots[side]
        first, end = self.slot_frames(side)
        x0, x1 = self.left(first), self.left(end)
        tracks = QtCore.QRectF(
            x0, self.m.ruler_h + self.m.row_h, x1 - x0, self.height() - self.m.ruler_h - self.m.row_h
        )
        p.fillRect(tracks, QtGui.QColor(0, 0, 0, 70))
        rows = panel_parts.TRACK_TYPES.index(SLOT_TRACK) + 1
        p.fillRect(
            tracks.adjusted(0, rows * self.m.row_h, 0, 0),
            QtGui.QBrush(QtGui.QColor(255, 255, 255, 26), QtCore.Qt.BDiagPattern),
        )
        rect = QtCore.QRectF(self.slot_rect(side, drag["trim"] if drag else None)).adjusted(0.5, 0.5, -0.5, -0.5)
        if rect.width() < 1:
            return
        fill, width = QtGui.QColor(*SLOT_RGB), outline_width()
        radius = min(2.0 * width, rect.height() / 3.0)
        p.setPen(QtGui.QPen(fill.darker(170), 1.0))
        p.setBrush(fill)
        p.drawRoundedRect(rect, radius, radius)
        if rect.width() > 16:
            block = QtGui.QPainterPath()
            block.addRoundedRect(rect, radius, radius)
            p.save()
            p.setClipPath(block)
            for x in (rect.left() - 0.5, rect.right() - 3.0):
                p.fillRect(QtCore.QRectF(x, rect.top(), 3.5, rect.height()), fill.lighter(150))
            p.restore()
        shown = slot["frames"] - sum(drag["trim"] if drag else slot["trim"])
        fm = p.fontMetrics()
        length = f"{shown / doc.FPS:.1f} s"
        inner = rect.toRect().adjusted(8, 0, -9, 0)
        area = self.scroll_area()
        if area is not None:
            inner.setLeft(min(max(inner.left(), area.horizontalScrollBar().value() + 6), inner.right()))
        if inner.width() > fm.horizontalAdvance(length) * 3:
            p.setPen(QtGui.QColor(255, 255, 255, 185))
            p.drawText(inner, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, length)
            inner.setRight(inner.right() - fm.horizontalAdvance(length) - 8)
        p.setPen(QtGui.QColor(255, 255, 255))
        text = slots.LABELS[side] + (f": {slot['name']}" if slot.get("name") else "")
        p.drawText(inner, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, fm.elidedText(text, QtCore.Qt.ElideRight, inner.width()))

    def paint_slot_markers(self, p, side, exposed):
        """a marker on every frame the slot has, only the ones in view get painted"""
        drag = (
            self.drag if self.drag is not None and self.drag["kind"] == "trim" and self.drag["side"] == side else None
        )
        first, end = self.slot_frames(side, drag["trim"] if drag else None)
        scale, y, size = self.scale(), self.track_y(SLOT_TRACK), max(self.m.row_h // 2 - 2, 4)
        lo, hi = max(first, self.frame_of(exposed.left() - size)), min(end - 1, self.frame_of(exposed.right() + size))
        if hi < lo:
            return
        chosen = frozenset(f for cid, f in self.marked if cid == SLOT_IDS[side] and lo <= f <= hi)
        ratio, pad = self.devicePixelRatioF(), math.ceil(size + outline_width()) + 1
        shows = (lo, hi, scale, y, size, chosen, ratio, pad)
        kept = self.slot_pictures.get(side)
        if kept is None or kept[0] != shows:
            x = math.floor(self.frame_x(lo)) - pad
            width = math.ceil(self.frame_x(hi)) + pad - x
            picture = QtGui.QPixmap(math.ceil(width * ratio), math.ceil(2 * pad * ratio))
            picture.setDevicePixelRatio(ratio)
            picture.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(picture)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.translate(-x, pad - y)
            self.draw_slot_markers(painter, lo, hi, chosen, y, size, scale)
            painter.end()
            kept = self.slot_pictures[side] = (shows, picture, x, y - pad)
        p.drawPixmap(kept[2], kept[3], kept[1])

    def draw_slot_markers(self, p, lo, hi, chosen, y, size, scale):
        """slot markers lo to hi, one toothed band where the diamonds would overlap"""
        stretches, start = [], lo
        if chosen:
            for frame in range(lo + 1, hi + 1):
                if (frame in chosen) != (start in chosen):
                    stretches.append((start, frame - 1, start in chosen))
                    start = frame
        stretches.append((start, hi, start in chosen))
        p.setBrush(QtGui.QColor(*motion_node.SLOT_MARKER_RGB))
        pens = {
            False: QtGui.QPen(QtGui.QColor(0, 0, 0, 130), 1.0),
            True: QtGui.QPen(QtGui.QColor(255, 255, 255), outline_width()),
        }
        for selected in (False, True):
            p.setPen(pens[selected])
            for a, b, is_selected in stretches:
                if is_selected != selected:
                    continue
                if scale >= 2 * size:
                    for frame in range(a, b + 1):
                        p.drawPolygon(self.markers_outline(frame, frame, y, size, scale))
                else:
                    p.drawPolygon(self.markers_outline(a, b, y, size, scale))

    def markers_outline(self, a, b, y, size, scale):
        """outline of the diamonds of frames a to b as one shape"""
        dip = min(scale / 2.0, size)
        if scale < 2.0:
            top = [(self.frame_x(a), y - size), (self.frame_x(b), y - size)] if b > a else [(self.frame_x(a), y - size)]
        else:
            top = []
            for frame in range(a, b + 1):
                x = self.frame_x(frame)
                top.append((x, y - size))
                if frame < b:
                    top.append((x + scale / 2.0, y - size + dip))
        points = (
            [(self.frame_x(a) - size, y)]
            + top
            + [(self.frame_x(b) + size, y)]
            + [(x, 2 * y - above) for x, above in reversed(top)]
        )
        return QtGui.QPolygonF([QtCore.QPointF(x, v) for x, v in points])

    def paint_prompt(self, p, look, pr):
        rect = QtCore.QRectF(self.prompt_rect(pr)).adjusted(0.5, 0.5, -0.5, -0.5)
        fill, width = QtGui.QColor(*CLIP_RGB), outline_width()
        kept = bool(pr.get(timeline.KEPT))
        if kept:
            fill = QtGui.QColor(*(round(c * 0.55 + g * 0.45) for c, g in zip(CLIP_RGB, SLOT_RGB))).darker(125)
            x0, x1 = self.left(pr["start_frame"]), self.left(pr["end_frame"])
            p.fillRect(
                QtCore.QRectF(
                    x0, self.m.ruler_h + self.m.row_h, x1 - x0, self.height() - self.m.ruler_h - self.m.row_h
                ),
                QtGui.QColor(0, 0, 0, 55),
            )
        radius = min(2.0 * width, rect.height() / 3.0)
        p.setPen(QtGui.QPen(fill.darker(170), 1.0))
        p.setBrush(fill)
        p.drawRoundedRect(rect, radius, radius)
        if rect.width() > 16:
            block = QtGui.QPainterPath()
            block.addRoundedRect(rect, radius, radius)
            p.save()
            p.setClipPath(block)
            p.fillRect(QtCore.QRectF(rect.right() - 3.0, rect.top(), 3.5, rect.height()), QtGui.QColor(150, 190, 245))
            p.restore()
        if pr["id"] == self.selected:
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), width))
            p.setBrush(QtCore.Qt.NoBrush)
            inner = rect.adjusted(width / 2, width / 2, -width / 2, -width / 2)
            p.drawRoundedRect(inner, max(radius - width / 2, 0.0), max(radius - width / 2, 0.0))
        fm = p.fontMetrics()
        length = f"{(pr['end_frame'] - pr['start_frame']) / doc.FPS:.1f} s"
        inner = self.prompt_rect(pr).adjusted(6, 0, -9, 0)
        area = self.scroll_area()
        if area is not None:
            inner.setLeft(min(max(inner.left(), area.horizontalScrollBar().value() + 6), inner.right()))
        if inner.width() > fm.horizontalAdvance(length) * 3:
            p.setPen(QtGui.QColor(255, 255, 255, 185))
            p.drawText(inner, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, length)
            inner.setRight(inner.right() - fm.horizontalAdvance(length) - 8)
        p.setPen(QtGui.QColor(255, 255, 255, 200 if kept else 255))
        text = pr["text"]
        if kept:
            room = inner.width() - fm.horizontalAdvance(" (kept)")
            text = fm.elidedText(text, QtCore.Qt.ElideRight, max(room, 0)) + " (kept)"
        p.drawText(inner, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, fm.elidedText(text, QtCore.Qt.ElideRight, inner.width()))

    def track_y(self, ctype):
        return self.m.ruler_h + (panel_parts.TRACK_TYPES.index(ctype) + 1) * self.m.row_h + self.m.row_h // 2

    def paint_constraint(self, p, c, frames=None, alpha=255, marked=False, changed=False):
        scale, y = self.scale(), self.track_y(c["type"])
        size = max(self.m.row_h // 2 - 2, 4)
        color = QtGui.QColor(*(motion_node.UNAPPLIED_MARKER_RGB if changed else motion_node.MARKER_RGB), alpha)
        outline = (
            QtGui.QPen(QtGui.QColor(255, 255, 255, alpha), outline_width())
            if marked
            else QtGui.QPen(QtGui.QColor(0, 0, 0, alpha * 130 // 255), 1.0)
        )
        p.setBrush(color)
        for run in timeline.runs(c["frames"] if frames is None else frames):
            p.setPen(outline)
            if len(run) > 1:
                p.drawRoundedRect(QtCore.QRectF(self.left(run[0]), y - size / 2, len(run) * scale, size), 2, 2)
                mark = QtCore.QLineF(self.left(run[0]) + 2, y, self.left(run[-1] + 1) - 2, y)
            else:
                cx = self.frame_x(run[0])
                p.drawPolygon(
                    QtGui.QPolygonF(
                        [
                            QtCore.QPointF(cx, y - size),
                            QtCore.QPointF(cx + size, y),
                            QtCore.QPointF(cx, y + size),
                            QtCore.QPointF(cx - size, y),
                        ]
                    )
                )
                mark = QtCore.QLineF(cx - size + 2, y, cx + size - 2, y)
            if c.get("heading"):
                p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, alpha), 1.5))
                p.drawLine(mark)
                p.setPen(QtCore.Qt.NoPen)


class Panel(QtWidgets.QWidget):
    def __init__(self, parm_editor_factory=None):
        super().__init__()
        self._node = None
        self.refreshing = False
        self.hover_hint = ""
        self.doc_text, self.doc = None, None
        self.parm_editor = None
        self.parm_editor_factory = parm_editor_factory or (lambda node: hou.qt.ParmDialog(node, compact=True))
        self.timeline = panel_parts.TimelineArea(Canvas())
        canvas = self.timeline.canvas
        canvas.frame_requested.connect(lambda frame: self.with_node(motion_node.go_to_frame, frame))
        canvas.edit_requested.connect(self.edit_pose)
        canvas.copy_requested.connect(lambda frame: self.with_node(motion_node.copy_pose, frame))
        canvas.paste_requested.connect(self.paste_pose)
        self.status = panel_parts.StatusWidget()
        self.status.dismissed.connect(self.dismiss_error)
        self.buttons = QtWidgets.QWidget()
        self.button_rows = QtWidgets.QVBoxLayout(self.buttons)
        self.button_rows.setSpacing(4)
        self.generate_button = QtWidgets.QPushButton("Generate")
        self.generate_button.clicked.connect(self.press_generate)
        self.button_rows.addWidget(self.generate_button, 0, QtCore.Qt.AlignLeft)
        self.buttons.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.clip_fields = panel_parts.ClipFields()
        self.divider = QtWidgets.QFrame()
        self.divider.setFrameShape(QtWidgets.QFrame.HLine)
        self.divider.setFrameShadow(QtWidgets.QFrame.Sunken)
        self.divider_box = QtWidgets.QWidget()
        around = QtWidgets.QVBoxLayout(self.divider_box)
        around.setContentsMargins(0, panel_parts.DIVIDER_SPACE, 0, panel_parts.DIVIDER_SPACE)
        around.addWidget(self.divider)
        self.divider_box.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.clip_fields.run = self.edit_clip
        self.clip_fields.preview = self.preview_clip
        fixed = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self.timeline.setSizePolicy(fixed)
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)
        self.stack = QtWidgets.QVBoxLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.setSpacing(4)
        self.stack.addWidget(self.timeline, 0)
        self.stack.addWidget(self.status, 0)
        self.stack.addWidget(self.clip_fields, 0)
        self.stack.addWidget(self.buttons, 0)
        self.stack.addWidget(self.divider_box, 0)
        self.stack.addStretch(1)
        self.style_generate()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        canvas.prompt_add_requested.connect(self.add_prompt)
        canvas.prompt_text_requested.connect(lambda pid, text: self.edit(timeline_edit.set_prompt_text, pid, text))
        canvas.prompt_resize_requested.connect(lambda pid, n: self.edit(timeline_edit.resize_prompt, pid, n))
        canvas.prompt_delete_requested.connect(lambda pid: self.edit(timeline_edit.delete_prompt, pid))
        canvas.prompt_select_requested.connect(lambda pid: self.edit(timeline_edit.select_prompt, pid))
        canvas.prompt_keep_requested.connect(lambda pid, on: self.edit(timeline_edit.set_kept, pid, on))
        canvas.slot_trim_requested.connect(
            lambda side, start, end: self.edit(timeline_edit.trim_slot, side, start, end)
        )
        canvas.slot_copy_requested.connect(lambda frame: self.with_node(motion_node.copy_slot_pose, frame))
        canvas.slot_markers_copy_requested.connect(
            lambda runs, frames, quiet: self.edit(timeline_edit.copy_runs, runs, quiet, frames)
        )
        canvas.add_at_requested.connect(lambda ctype, frame: self.with_node(motion_node.add_constraint, ctype, frame))
        canvas.runs_move_requested.connect(self.move_runs)
        canvas.selection_ended.connect(self.refresh)
        canvas.reset_requested.connect(lambda runs: self.edit(timeline_edit.reset_runs, runs))
        canvas.runs_delete_requested.connect(lambda runs: self.edit(timeline_edit.delete_runs, runs))
        canvas.markers_copy_requested.connect(lambda runs, quiet: self.edit(timeline_edit.copy_runs, runs, quiet))
        canvas.markers_cut_requested.connect(lambda runs: self.edit(timeline_edit.cut_runs, runs))
        canvas.markers_paste_requested.connect(self.paste_markers)
        canvas.range_requested.connect(lambda ctype, a, b: self.edit(timeline_edit.add_range, ctype, a, b))
        canvas.heading_requested.connect(lambda runs, on: self.edit_markers(timeline_edit.set_heading, runs, on))
        canvas.runs_type_requested.connect(
            lambda runs, ctype: self.edit_markers(timeline_edit.change_runs, runs, ctype, to=ctype)
        )
        canvas.hint_changed.connect(self.show_hover_hint)
        canvas.play_requested.connect(self.toggle_play)
        canvas.step_requested.connect(self.step_frame)
        self.reset_button = QtWidgets.QPushButton("Reset Selected")
        self.clear_button = QtWidgets.QPushButton("Clear All Constraints")
        self.reset_button.clicked.connect(self.reset_selected)
        self.clear_button.clicked.connect(lambda: self.edit(timeline_edit.clear_all))
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(4)
        row.addWidget(self.reset_button)
        row.addWidget(self.clear_button)
        row.addStretch(1)
        self.button_rows.addLayout(row)
        self.place_buttons()
        self.guide_key = None
        self.playbar_callback = None
        if hou.isUIAvailable():
            self.playbar_callback = self.on_playbar
            hou.playbar.addEventCallback(self.playbar_callback)

    @property
    def node(self):
        """the node the panel shows, None from the moment it's deleted"""
        if self._node is not None:
            try:
                self._node.path()
            except hou.ObjectWasDeleted:
                self._node = None
        return self._node

    @node.setter
    def node(self, node):
        self._node = node

    def tick(self):
        """refresh between cooks, never inside one"""
        motion_node.when_idle(("panel", id(self)), self.refresh_if_alive)

    def refresh_if_alive(self):
        try:
            self.refresh()
        except RuntimeError:
            pass

    def set_node(self, node):
        self.node = node
        if node is not None:
            if self.parm_editor is None:
                self.parm_editor = self.parm_editor_factory(node)
                self.stack.takeAt(self.stack.count() - 1)
                self.stack.addWidget(self.parm_editor, 1)
            else:
                self.parm_editor.setNode(node)
            motion_node.watch(node)
        self.refresh()

    def refresh(self):
        """cheap, runs five times a second"""
        self.refresh_node()
        self.refresh_timeline()

    def refresh_node(self):
        if self.refreshing or not self.isVisible():
            return
        self.refreshing = True
        try:
            if self.node is None:
                return
            self.status.show_status(motion_node.get_status(self.node))
            self.generate_button.setText("Cancel" if self.node.evalParm("busy") else "Generate")
            self.style_generate()
            self.clip_fields.refresh(self.node)
            self.place_buttons()
            self.status.show_hint(self.hover_hint or motion_node.pose_hint(self.node))
            text = self.node.parm("kimodo_doc").unexpandedString()
            if text != self.doc_text:
                self.doc_text, self.doc = text, motion_node.read_doc(self.node)
            d = self.doc
            canvas = self.timeline.canvas
            changed = motion_node.changed_keyframes(self.node)
            if changed != canvas.changed:
                canvas.changed = changed
                canvas.update()
            canvas.set_state(d["prompts"], motion_node.current_frame(self.node), d["constraints"], motion_node.slots_of(self.node))
        except (hou.ObjectWasDeleted, doc.DocError, slots.SlotError):
            self.node = None
        finally:
            self.refreshing = False

    def buttons_right(self):
        """where the parm editor's menus end"""
        editor = self.parm_editor.mapTo(self, QtCore.QPoint(0, 0)).x() if self.parm_editor is not None else 0
        return editor + round(panel_parts.MENU_RIGHT * panel_parts.ui_scale())

    def style_generate(self):
        """generate in the clips' blue, plain while it reads cancel"""
        accent = QtGui.QColor(*panel_parts.ACCENT_RGB)
        style = (
            ""
            if self.generate_button.text() == "Cancel"
            else panel_parts.GENERATE_STYLE.format(
                normal=accent.name(),
                hover=accent.lighter(115).name(),
                down=accent.darker(120).name(),
                edge=accent.darker(150).name(),
                radius=max(round(3 * panel_parts.ui_scale()), 2),
            )
        )
        if self.generate_button.styleSheet() != style:
            self.generate_button.setStyleSheet(style)

    def place_buttons(self):
        left = self.timeline.labels.width()
        if self.button_rows.contentsMargins().left() != left:
            self.button_rows.setContentsMargins(left, 0, 0, 0)
        size = QtCore.QSize(
            max(self.buttons_right() - left, 50),
            round(QtWidgets.QPushButton().sizeHint().height() * panel_parts.GENERATE_TALLER),
        )
        if self.generate_button.size() != size:
            self.generate_button.setFixedSize(size)
        self.clip_fields.place(left)
        half = (self.generate_button.width() - 4) // 2
        for button in (self.reset_button, self.clear_button):
            if button.width() != half:
                button.setFixedWidth(half)

    def edit_clip(self, fn, *args):
        self.with_node(fn, *args)
        self.refresh()

    def preview_clip(self, pid, frames):
        """while duration is dragged the timeline shows the clip that long"""
        canvas = self.timeline.canvas
        if pid is None:
            canvas.preview = None
        else:
            shown = {"prompts": [dict(p) for p in canvas.prompts], "constraints": []}
            timeline.resize_prompt(shown, pid, frames)
            canvas.preview = shown["prompts"]
        canvas.update()

    def press_generate(self):
        """generate, or cancel while a generation runs"""
        if self.node is not None:
            self.with_node(motion_node.cancel if self.node.evalParm("busy") else motion_node.generate)
            self.refresh()

    def with_node(self, fn, *args):
        if self.node is not None:
            try:
                fn(self.node, *args)
            except hou.Error as e:
                motion_node.set_status(self.node, e.instanceMessage())
            except rig.NotReady as e:
                motion_node.set_status(self.node, f"The rig is not ready: {e}. Try again.")
            self.refresh()

    def paste_pose(self, ctype, keep_root):
        if self.node is not None:
            self.with_node(motion_node.paste_pose, ctype, motion_node.current_frame(self.node), keep_root)

    def edit_pose(self):
        if self.node is not None:
            motion_node.edit_pose(self.node)
            self.refresh()

    def dismiss_error(self):
        if self.node is not None:
            motion_node.clear_error(self.node)
            self.refresh()

    def refresh_timeline(self):
        node = self.node
        self.timeline.setEnabled(node is not None)
        if node is None:
            self.status.show_hint("Select a Kimodo Motion node.")
        else:
            self.timeline.canvas.set_smooth_path(bool(node.evalParm("smooth_root_path")))
            d = self.doc
            canvas = self.timeline.canvas
            if d is not None and d["prompts"]:
                selected = d["prompts"][motion_node.selected_prompt(node, d)]["id"]
                if selected != canvas.selected:
                    canvas.selected = selected
                    canvas.update()
            canvas.resettable = motion_node.can_reset(node)
            canvas.keepable = motion_node.keepable(node)
            self.reset_button.setEnabled(bool(canvas.marked) and canvas.can_reset(canvas.marked_runs()))
            if motion_node.is_editing(node) and not canvas.busy_selecting():
                posed = {(c["id"], f) for c in canvas.markers() for f in (timeline.run_at(c, canvas.frame) or ())}
                if posed != canvas.marked:
                    canvas.marked = posed
                    canvas.update()
            key = (
                node.parm("kimodo_doc").unexpandedString(),
                node.parm("kimodo_poses").unexpandedString(),
                node.evalParm("smooth_root_path"),
            )
            if key != self.guide_key:
                self.guide_key = key
                timeline_edit.update_root_path_guide(node)

    def reset_selected(self):
        runs = [(c["id"], run) for c, run in self.timeline.canvas.marked_runs()]
        if runs:
            self.edit(timeline_edit.reset_runs, runs)

    def show_hover_hint(self, text):
        self.hover_hint = text
        if self.node is not None:
            self.status.show_hint(text or motion_node.pose_hint(self.node))

    def on_playbar(self, event_type, frame):
        if event_type == hou.playbarEvent.FrameChanged and self.node is not None:
            self.timeline.canvas.set_frame(motion_node.current_frame(self.node))

    def step_frame(self, step):
        if self.node is not None:
            motion_node.go_to_frame(self.node, max(motion_node.current_frame(self.node) + step, 0))

    def toggle_play(self):
        if hou.isUIAvailable():
            hou.playbar.stop() if hou.playbar.isPlaying() else hou.playbar.play()

    def close_panel(self):
        if self.playbar_callback is not None:
            hou.playbar.removeEventCallback(self.playbar_callback)
            self.playbar_callback = None
        self.timer.stop()
        self.node = None

    def edit(self, fn, *args):
        """run a timeline edit, errors go into the node's status"""
        if self.node is None:
            return None
        result = None
        try:
            result = fn(self.node, *args)
        except hou.Error as e:
            motion_node.set_status(self.node, e.instanceMessage())
        except (rig.NotReady, doc.DocError) as e:
            motion_node.set_status(self.node, f"Not done: {e}.")
        self.refresh()
        return result

    def edit_markers(self, fn, runs, *args, to=None):
        """an edit that can split markers off into constraints of their own"""
        canvas = self.timeline.canvas
        types = {c["id"]: c["type"] for c in canvas.constraints}
        acted = {(cid, f) for cid, run in runs for f in run}
        wanted = {(to if to and (cid, f) in acted else types[cid], f) for cid, f in canvas.marked if cid in types}
        done = self.edit(fn, runs, *args)
        if done:
            canvas.marked = {(c["id"], f) for c in canvas.constraints for f in c["frames"] if (c["type"], f) in wanted}
            canvas.update()
        return done

    def move_runs(self, runs, delta):
        canvas = self.timeline.canvas
        before, key = canvas.marked, constraints_key(canvas.constraints)
        canvas.marked = canvas.moved_marks(runs, delta)
        if not self.edit(timeline_edit.move_runs, runs, delta):
            canvas.marked = before
            canvas.update()
        else:
            canvas.remember_move(key, before)

    def paste_markers(self, frame):
        pasted = self.edit(timeline_edit.paste_runs, frame)
        if pasted:
            canvas = self.timeline.canvas
            canvas.marked = {(cid, f) for cid, frames in pasted for f in frames}
            canvas.update()

    def add_prompt(self):
        pid = self.edit(timeline_edit.add_prompt)
        if pid:
            self.timeline.canvas.edit_text(pid)
