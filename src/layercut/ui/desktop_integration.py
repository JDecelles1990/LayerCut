"""Desktop integration: layered app icon, global hotkey (Ctrl+Win+F8), and single-instance IPC."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication, QMainWindow

HOTKEY_LABEL = "Ctrl+Win+F8"
DEFAULT_HOTKEY_ID = 0x4C43  # "LC"

# Win32 constants for RegisterHotKey / WM_HOTKEY / ShowWindow
WM_HOTKEY = 0x0312
MOD_CONTROL = 0x0002
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
VK_F8 = 0x77
SW_SHOW = 5
SW_RESTORE = 9


def build_app_icon() -> QIcon:
    """Render a crisp multi-resolution LayerCut stacked-layers icon."""
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        s = float(size)
        pad = s * 0.06
        bg_rect = QRectF(pad, pad, s - 2.0 * pad, s - 2.0 * pad)
        radius = s * 0.22

        bg_grad = QLinearGradient(bg_rect.topLeft(), bg_rect.bottomRight())
        bg_grad.setColorAt(0.0, QColor("#1e293b"))
        bg_grad.setColorAt(1.0, QColor("#0b1120"))
        painter.setBrush(bg_grad)
        border_w = max(1.0, s * 0.045)
        painter.setPen(QPen(QColor("#38bdf8"), border_w))
        painter.drawRoundedRect(bg_rect, radius, radius)

        def _draw_layer(y_center: float, fill_hex: str, edge_hex: str) -> None:
            half_w = s * 0.30
            half_h = s * 0.135
            cx = s * 0.50
            poly = QPolygonF(
                [
                    QPointF(cx, y_center - half_h),
                    QPointF(cx + half_w, y_center),
                    QPointF(cx, y_center + half_h),
                    QPointF(cx - half_w, y_center),
                ]
            )
            path = QPainterPath()
            path.addPolygon(poly)
            path.closeSubpath()
            painter.setBrush(QColor(fill_hex))
            painter.setPen(QPen(QColor(edge_hex), max(0.8, s * 0.025)))
            painter.drawPath(path)

        # Bottom-to-top stacked video layers matching LayerCut's palette.
        _draw_layer(s * 0.66, "#2563eb", "#93c5fd")
        _draw_layer(s * 0.50, "#0891b2", "#67e8f9")
        _draw_layer(s * 0.34, "#d97706", "#fde68a")

        painter.end()
        icon.addPixmap(pixmap)
    return icon


def bring_window_to_front(window: QMainWindow) -> None:
    """Show, restore if minimized, raise, and activate a main window."""
    if window.isMinimized():
        window.showNormal()
    else:
        window.show()

    state = (window.windowState() & ~Qt.WindowState.WindowMinimized) | Qt.WindowState.WindowActive
    window.setWindowState(state)
    window.raise_()
    window.activateWindow()

    if sys.platform == "win32":
        import ctypes

        try:
            hwnd = int(window.winId())
            user32 = ctypes.WinDLL("user32", use_last_error=True)
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            else:
                user32.ShowWindow(hwnd, SW_SHOW)
            user32.SetForegroundWindow(hwnd)
        except Exception:
            # Qt show/raise/activate already ran; never fail showing the UI.
            pass


def default_instance_server_name() -> str:
    """Return a per-user QLocalServer name for LayerCut single-instance IPC."""
    raw_user = os.environ.get("USERNAME") or os.environ.get("USER") or "default"
    safe_user = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_user).strip("_") or "default"
    return f"LayerCut_Instance_{safe_user}"


def notify_existing_instance(
    payload: dict[str, Any],
    *,
    server_name: str | None = None,
    timeout_ms: int = 250,
) -> bool:
    """Send a JSON command to an already-running LayerCut instance.

    Returns True when an existing instance accepted the message.
    """
    target = server_name or default_instance_server_name()
    socket = QLocalSocket()
    socket.connectToServer(target)
    if not socket.waitForConnected(timeout_ms):
        socket.abort()
        return False

    data = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    socket.write(data)
    socket.flush()
    if socket.bytesToWrite() > 0:
        socket.waitForBytesWritten(timeout_ms)
    socket.disconnectFromServer()
    if socket.state() != QLocalSocket.LocalSocketState.UnconnectedState:
        socket.waitForDisconnected(100)
    return True


class SingleInstanceBridge(QObject):
    """QLocalServer listener that wakes the running instance on secondary launches."""

    activationRequested = Signal(dict)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._server: QLocalServer | None = None
        self._server_name: str | None = None
        self._clients: dict[QLocalSocket, bytearray] = {}

    @property
    def is_listening(self) -> bool:
        return self._server is not None and self._server.isListening()

    @property
    def server_name(self) -> str | None:
        return self._server_name

    def start_listening(self, *, server_name: str | None = None) -> bool:
        self.close()
        target = server_name or default_instance_server_name()
        QLocalServer.removeServer(target)
        server = QLocalServer(self)
        server.newConnection.connect(self._on_new_connection)
        if not server.listen(target):
            server.deleteLater()
            return False
        self._server = server
        self._server_name = target
        return True

    def _emit_line(self, line: bytes) -> None:
        stripped = line.strip()
        if not stripped:
            return
        try:
            parsed = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = {"action": "show"}
        if isinstance(parsed, dict):
            self.activationRequested.emit(parsed)

    def _drain_client(self, client: QLocalSocket, *, flush_remainder: bool = False) -> None:
        acc = self._clients.get(client)
        if acc is None:
            return
        chunk = bytes(client.readAll())
        if chunk:
            acc.extend(chunk)
        while b"\n" in acc:
            line, rest = bytes(acc).split(b"\n", 1)
            acc[:] = rest
            self._emit_line(line)
        if flush_remainder and acc:
            remainder = bytes(acc)
            acc.clear()
            self._emit_line(remainder)

    def _on_client_ready_read(self) -> None:
        client = self.sender()
        if isinstance(client, QLocalSocket):
            self._drain_client(client)

    def _on_client_disconnected(self) -> None:
        client = self.sender()
        if not isinstance(client, QLocalSocket):
            return
        self._drain_client(client, flush_remainder=True)
        self._clients.pop(client, None)
        client.deleteLater()

    def _on_new_connection(self) -> None:
        if self._server is None:
            return
        while self._server.hasPendingConnections():
            client = self._server.nextPendingConnection()
            if client is None:
                continue
            self._clients[client] = bytearray()
            client.readyRead.connect(self._on_client_ready_read)
            client.disconnected.connect(self._on_client_disconnected)
            if client.bytesAvailable() > 0:
                self._drain_client(client)

    def close(self) -> None:
        for client in list(self._clients.keys()):
            self._clients.pop(client, None)
            try:
                client.readyRead.disconnect(self._on_client_ready_read)
            except (RuntimeError, TypeError):
                pass
            try:
                client.disconnected.disconnect(self._on_client_disconnected)
            except (RuntimeError, TypeError):
                pass
            client.abort()
            client.deleteLater()

        if self._server is None:
            return
        self._server.close()
        if self._server_name:
            QLocalServer.removeServer(self._server_name)
        self._server.deleteLater()
        self._server = None
        self._server_name = None


class _Win32HotkeyEventFilter(QAbstractNativeEventFilter):
    """QAbstractNativeEventFilter matching WM_HOTKEY messages for a single hotkey ID."""

    def __init__(self, hotkey_id: int, on_hotkey: Callable[[], None]) -> None:
        super().__init__()
        self._hotkey_id = int(hotkey_id)
        self._on_hotkey = on_hotkey

    def nativeEventFilter(self, eventType: Any, message: Any) -> tuple[bool, int]:
        et = bytes(eventType)
        if et in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            import ctypes.wintypes

            msg = ctypes.wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY and int(msg.wParam) == self._hotkey_id:
                self._on_hotkey()
                return True, 0
        return False, 0


class GlobalHotkeyManager(QObject):
    """Registers and dispatches the system-wide Ctrl+Win+F8 hotkey on Windows."""

    activated = Signal()

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        hotkey_id: int = DEFAULT_HOTKEY_ID,
        modifiers: int = MOD_CONTROL | MOD_WIN | MOD_NOREPEAT,
        virtual_key: int = VK_F8,
    ) -> None:
        super().__init__(parent)
        self._hotkey_id = int(hotkey_id)
        self._modifiers = int(modifiers)
        self._virtual_key = int(virtual_key)
        self._registered = False
        self._last_error = 0
        self._filter: _Win32HotkeyEventFilter | None = None
        self._installed_app: QApplication | None = None

    @property
    def is_registered(self) -> bool:
        return self._registered

    @property
    def last_error(self) -> int:
        return self._last_error

    @property
    def shortcut_label(self) -> str:
        return HOTKEY_LABEL

    def register(self) -> bool:
        """Register the global hotkey on the current GUI thread."""
        if sys.platform != "win32":
            self._last_error = 0
            return False
        if self._registered:
            return True

        import ctypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        ctypes.set_last_error(0)
        ok = bool(user32.RegisterHotKey(None, self._hotkey_id, self._modifiers, self._virtual_key))
        if not ok:
            self._last_error = int(ctypes.get_last_error())
            return False

        self._last_error = 0
        self._registered = True

        app = QApplication.instance()
        if isinstance(app, QApplication):
            flt = _Win32HotkeyEventFilter(self._hotkey_id, self._emit_activated)
            app.installNativeEventFilter(flt)
            self._filter = flt
            self._installed_app = app
        return True

    def _emit_activated(self) -> None:
        self.activated.emit()

    def unregister(self) -> None:
        """Remove native event filter and unregister the Win32 hotkey idempotently."""
        if self._filter is not None and self._installed_app is not None:
            try:
                self._installed_app.removeNativeEventFilter(self._filter)
            except RuntimeError:
                pass
        self._filter = None
        self._installed_app = None

        if self._registered and sys.platform == "win32":
            import ctypes

            user32 = ctypes.WinDLL("user32", use_last_error=True)
            user32.UnregisterHotKey(None, self._hotkey_id)
        self._registered = False
