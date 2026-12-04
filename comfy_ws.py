"""Zero-dependency loopback RFC 6455 WebSocket client for live ComfyUI step progress."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import time
from typing import Any, Callable
from urllib.parse import quote, urlsplit

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _ensure_bytes(sock: socket.socket, buf: bytearray, needed: int) -> None:
    while len(buf) < needed:
        chunk = sock.recv(needed - len(buf))
        if not chunk:
            raise EOFError("WebSocket connection closed prematurely.")
        buf.extend(chunk)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    _ensure_bytes(sock, buf, n)
    return bytes(buf)


def encode_client_frame(opcode: int, payload: bytes = b"") -> bytes:
    """Build a masked RFC 6455 client-to-server WebSocket frame."""
    header = bytearray()
    header.append(0x80 | (opcode & 0x0F))
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(header) + masked


def read_server_frame(
    sock: socket.socket,
    max_payload: int = 8 * 1024 * 1024,
    buf: bytearray | None = None,
) -> tuple[int, bytes]:
    """Read one RFC 6455 frame (server-to-client, unmasked or masked) from a socket."""
    active = buf if buf is not None else bytearray()
    _ensure_bytes(sock, active, 2)
    first, second = active[0], active[1]
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    length = second & 0x7F
    offset = 2
    if length == 126:
        _ensure_bytes(sock, active, offset + 2)
        length = struct.unpack("!H", active[offset : offset + 2])[0]
        offset += 2
    elif length == 127:
        _ensure_bytes(sock, active, offset + 8)
        length = struct.unpack("!Q", active[offset : offset + 8])[0]
        offset += 8
    if length > max_payload:
        raise ValueError("WebSocket frame exceeds safety limit.")
    mask_len = 4 if masked else 0
    _ensure_bytes(sock, active, offset + mask_len + length)
    mask = bytes(active[offset : offset + mask_len]) if masked else b""
    offset += mask_len
    payload = bytes(active[offset : offset + length]) if length else b""
    offset += length
    del active[:offset]
    if masked:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def expected_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")


class LoopbackComfyWS:
    """Minimal RFC 6455 WebSocket client restricted strictly to loopback ComfyUI."""

    def __init__(self, base_http_url: str, client_id: str, timeout: float = 5.0) -> None:
        parsed = urlsplit(base_http_url)
        if parsed.scheme != "http" or parsed.hostname not in LOOPBACK_HOSTS:
            raise ValueError("ComfyUI WebSocket must connect strictly to a loopback HTTP endpoint.")
        self.host = parsed.hostname
        self.port = parsed.port or 80
        self.client_id = client_id
        self.timeout = timeout
        self.sock: socket.socket | None = None
        self._buf = bytearray()

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        sock.settimeout(self.timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /ws?clientId={quote(self.client_id, safe='')} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))
        header_buf = bytearray()
        while b"\r\n\r\n" not in header_buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise OSError("ComfyUI WebSocket closed during handshake.")
            header_buf.extend(chunk)
            if len(header_buf) > 16384:
                sock.close()
                raise ValueError("WebSocket handshake header too large.")
        raw_head, _sep, leftover = bytes(header_buf).partition(b"\r\n\r\n")
        raw_headers = raw_head.decode("iso-8859-1", errors="replace")
        lines = raw_headers.splitlines()
        if not lines or " 101 " not in lines[0]:
            sock.close()
            raise OSError(f"WebSocket upgrade rejected: {lines[0] if lines else 'empty'}")
        accept = ""
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                if k.strip().lower() == "sec-websocket-accept":
                    accept = v.strip()
                    break
        if accept != expected_accept(key):
            sock.close()
            raise ValueError("Invalid WebSocket Sec-WebSocket-Accept header.")
        self._buf = bytearray(leftover)
        self.sock = sock

    def recv_json(self, timeout: float = 2.0) -> dict[str, Any] | None:
        if self.sock is None:
            raise RuntimeError("WebSocket is not connected.")
        self.sock.settimeout(timeout)
        try:
            opcode, payload = read_server_frame(self.sock, buf=self._buf)
        except socket.timeout:
            return None
        if opcode == 0x8:  # close
            raise EOFError("WebSocket closed by server.")
        if opcode == 0x9:  # ping -> pong
            self.sock.sendall(encode_client_frame(0xA, payload))
            return None
        if opcode == 0x1:  # text JSON frame
            try:
                parsed = json.loads(payload.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else None
            except ValueError:
                return None
        # Binary preview frames (0x2) and pong (0xA) are safely skipped.
        return None

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.sendall(encode_client_frame(0x8))
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
            self._buf.clear()

    def __enter__(self) -> LoopbackComfyWS:
        self.connect()
        return self

    def __exit__(self, *_exc: Any) -> bool:
        self.close()
        return False


def watch_prompt_ws(
    base_http_url: str,
    client_id: str,
    prompt_id: str,
    *,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    """Stream live step/node progress from ComfyUI /ws until prompt_id finishes or errors."""
    deadline = time.monotonic() + timeout
    last_step = 0
    total_steps = 0
    current_node = ""
    with LoopbackComfyWS(base_http_url, client_id, timeout=5.0) as ws:
        while time.monotonic() < deadline:
            msg = ws.recv_json(timeout=2.0)
            if not msg:
                continue
            mtype = str(msg.get("type") or "")
            data = msg.get("data") or {}
            if not isinstance(data, dict):
                continue
            msg_pid = data.get("prompt_id")
            if msg_pid is not None and msg_pid != prompt_id:
                continue
            if mtype == "executing":
                node = data.get("node")
                if node is None:
                    return {"finished": True, "error": None, "last_step": last_step, "total_steps": total_steps}
                current_node = str(node)
                if progress_cb:
                    progress_cb({"event": "executing", "node": current_node, "step": last_step, "total_steps": total_steps})
            elif mtype == "progress":
                last_step = int(data.get("value") or 0)
                total_steps = int(data.get("max") or 0)
                node = str(data.get("node") or current_node)
                pct = round(min(100.0, (last_step / max(1, total_steps)) * 100.0), 1) if total_steps > 0 else 0.0
                if progress_cb:
                    progress_cb({
                        "event": "progress",
                        "node": node,
                        "step": last_step,
                        "total_steps": total_steps,
                        "percent": pct,
                    })
            elif mtype == "execution_error":
                detail = (
                    f"ComfyUI execution error in node {data.get('node_id')} ({data.get('node_type')}): "
                    f"{data.get('exception_type')}: {data.get('exception_message')}"
                )
                return {"finished": False, "error": detail, "last_step": last_step, "total_steps": total_steps}
    raise ValueError("Timed out waiting for ComfyUI WebSocket completion.")
