"""Show an Android phone's screen to SafeSpace as if it were an IP Webcam.

    adb screenrecord (H.264, over USB) -> ffmpeg -> latest JPEG -> /shot.jpg

Usage:   python screen_bridge.py [--crop LEFT,TOP,WIDTH,HEIGHT] [--port 8090]
Then add a camera in the dashboard: IP 127.0.0.1, port 8090, path /video.

--crop is in percent of the phone screen, e.g. --crop 0,10,100,40 keeps a band
40% high that starts 10% from the top.  Needs adb and ffmpeg.  Listens on this
computer only.  Everything visible on the phone (notifications too) is captured.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional, Tuple

SOI, EOI = b"\xff\xd8", b"\xff\xd9"


def split_jpegs(buffer: bytes) -> Tuple[List[bytes], bytes]:
    """Complete JPEGs found in `buffer`, plus the unfinished remainder."""
    frames: List[bytes] = []
    while True:
        start = buffer.find(SOI)
        if start < 0:
            return frames, buffer[-1:]  # may be the first half of a marker
        end = buffer.find(EOI, start + 2)
        if end < 0:
            return frames, buffer[start:]
        frames.append(buffer[start : end + 2])
        buffer = buffer[end + 2 :]


def video_filter(crop: Optional[str], width: int) -> str:
    """ffmpeg filter: optional crop (percentages), then shrink to `width`."""
    parts = []
    if crop:
        values = [float(v) for v in crop.split(",")]
        if len(values) != 4:
            raise ValueError("--crop needs four numbers: LEFT,TOP,WIDTH,HEIGHT")
        x, y, w, h = values
        if min(x, y) < 0 or min(w, h) <= 0 or x + w > 100 or y + h > 100:
            raise ValueError("--crop must stay inside the screen (percentages 0-100).")
        parts.append(f"crop=iw*{w / 100}:ih*{h / 100}:iw*{x / 100}:ih*{y / 100}")
    parts.append(f"scale='min({width},iw)':-2")
    return ",".join(parts)


def parse_screen_size(dumpsys: str) -> Optional[str]:
    """Current (rotated) screen size, e.g. "2400x1080", from `dumpsys window displays`."""
    match = re.search(r"\bcur=(\d+x\d+)", dumpsys)
    return match.group(1) if match else None


class Capture:
    """Keeps the newest picture of the phone screen, restarting when needed."""

    def __init__(self, vf: str, serial: Optional[str] = None):
        self.vf = vf
        self.adb = ["adb"] + (["-s", serial] if serial else [])
        self.frame: Optional[bytes] = None
        self.count = 0
        self._lock = threading.Lock()

    def latest(self) -> Optional[bytes]:
        """None while capture is down, so the dashboard shows the camera offline.
        A still screen sends no new video, so the last picture stays valid."""
        with self._lock:
            return self.frame

    def screen_size(self) -> Optional[str]:
        try:
            out = subprocess.run(self.adb + ["shell", "dumpsys", "window", "displays"],
                                 capture_output=True, text=True, errors="replace", timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return parse_screen_size(out.stdout)

    def _stop_on_rotation(self, record: subprocess.Popen) -> None:
        """screenrecord keeps the size it started with, so a rotated phone would be
        shrunk into the old shape. End the recording; the caller starts a new one."""
        size = self.screen_size()
        while record.poll() is None:
            time.sleep(1)
            now = self.screen_size()
            if size and now and now != size:
                print(f"Phone rotated ({size} -> {now}). Restarting capture.", flush=True)
                record.kill()
                return
            size = size or now

    def run_forever(self) -> None:
        while True:
            started = time.monotonic()
            try:
                self._run_once()
            except Exception as e:  # keep serving; report and retry
                print(f"Capture error: {e}", flush=True)
            if time.monotonic() - started < 5:
                with self._lock:
                    self.frame = None
                print("Screen capture stopped (phone unplugged or locked?). Retrying in 2 s...", flush=True)
                time.sleep(2)

    def _run_once(self) -> None:
        # Android ends a recording after 3 minutes; the caller simply starts again.
        record = subprocess.Popen(
            self.adb + ["exec-out", "screenrecord", "--output-format=h264", "--bit-rate", "6000000",
                        "--time-limit", "180", "-"],
            stdout=subprocess.PIPE,
        )
        convert = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-probesize", "32768", "-analyzeduration", "0",
             # One decoder thread: more threads, or -fflags nobuffer / -flags
             # low_delay, hold pictures back for seconds.
             "-threads", "1", "-f", "h264", "-i", "pipe:0",
             "-vf", self.vf, "-fps_mode", "passthrough", "-f", "image2pipe", "-c:v", "mjpeg",
             "-q:v", "5", "-flush_packets", "1", "pipe:1"],
            stdin=record.stdout, stdout=subprocess.PIPE,
        )
        record.stdout.close()
        threading.Thread(target=self._stop_on_rotation, args=(record,), daemon=True).start()
        pending = b""
        try:
            while True:
                chunk = convert.stdout.read1(65536)
                if not chunk:
                    return
                frames, pending = split_jpegs(pending + chunk)
                if frames:
                    with self._lock:
                        self.frame = frames[-1]
                        self.count += len(frames)
        finally:
            for p in (record, convert):
                p.kill()
                p.wait()


def make_handler(capture: Capture):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            data = capture.latest() or b""
            self.send_response(200 if data else 503)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args) -> None:
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--crop", help="LEFT,TOP,WIDTH,HEIGHT in percent of the screen")
    parser.add_argument("--width", type=int, default=640, help="largest picture width sent (default 640)")
    parser.add_argument("--serial", help="adb device serial, if several are connected")
    args = parser.parse_args()
    capture = Capture(video_filter(args.crop, args.width), args.serial)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(capture))
    threading.Thread(target=capture.run_forever, daemon=True).start()
    print(f"Phone screen bridge on http://127.0.0.1:{args.port}/video  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
