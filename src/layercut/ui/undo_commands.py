"""QUndoCommand implementations for atomic and coalesced timeline/inspector edits."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import Any

from PySide6.QtGui import QUndoCommand


class ProjectSnapshotCommand(QUndoCommand):
    """Snapshot-based undo/redo command with optional continuous-edit merging."""

    def __init__(
        self,
        apply_snapshot: Callable[[dict[str, Any], str | None], None],
        before_dict: dict[str, Any],
        after_dict: dict[str, Any],
        before_selected_id: str | None,
        after_selected_id: str | None,
        text: str,
        *,
        already_applied: bool = False,
        merge_key: str | None = None,
    ) -> None:
        super().__init__(text)
        self._apply_snapshot = apply_snapshot
        self._before_dict = before_dict
        self._after_dict = after_dict
        self._before_selected_id = before_selected_id
        self._after_selected_id = after_selected_id
        self._skip_first_redo = bool(already_applied)
        self._merge_key = merge_key
        self._command_id = (
            (zlib.crc32(merge_key.encode("utf-8")) & 0x7FFFFFFF)
            if merge_key is not None
            else -1
        )

    def id(self) -> int:
        return self._command_id

    def mergeWith(self, other: QUndoCommand) -> bool:
        if not isinstance(other, ProjectSnapshotCommand):
            return False
        if self._merge_key is None or other._merge_key != self._merge_key:
            return False
        if self._after_selected_id != other._after_selected_id:
            return False
        self._after_dict = other._after_dict
        self._after_selected_id = other._after_selected_id
        return True

    def redo(self) -> None:
        if self._skip_first_redo:
            self._skip_first_redo = False
            return
        self._apply_snapshot(self._after_dict, self._after_selected_id)

    def undo(self) -> None:
        self._apply_snapshot(self._before_dict, self._before_selected_id)
