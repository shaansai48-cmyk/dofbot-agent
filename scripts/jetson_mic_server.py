#!/usr/bin/env python3
"""
Ultra-Lightweight USB Camera Mic HTTP Relay for Yahboom DOFBOT (Jetson Nano B01).

Why this exists:
  The Jetson Nano B01 only has 4 GB shared RAM and a Maxwell GPU (no FP16 Tensor Cores),
  so running multilingual Whisper speech translation directly on the Jetson risks OOM while
  YahboomArm.py + camera MJPEG are active. Instead, this <8 MB pure-stdlib relay streams raw
  16 kHz mono 16-bit PCM (~32 KB/s) from the DOFBOT USB camera mic (`plughw:2,0`) over Wi-Fi
  to your host laptop's GPU (`dofbot-agent --voice --mic-source robot` or `--mic-source auto`)
  for sub-200ms live GPU speech translation!

Usage on the Jetson Nano (Python 3.6+ stdlib only, zero pip dependencies):
  python3 jetson_mic_server.py --port 6501 --device plughw:2,0

Endpoints:
  GET /health      -> JSON status
  GET /audio_feed  -> Continuous raw 16 kHz mono S16_LE PCM audio stream
"""
import argparse
import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(alsa_device, sample_rate):
    class MicHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health":
                body = json.dumps(
                    {
                        "status": "ok",
                        "device": alsa_device,
                        "sample_rate": sample_rate,
                        "format": "S16_LE",
                        "channels": 1,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path != "/audio_feed":
                self.send_response(404)
                self.end_headers()
                return

            cmd = [
                "arecord",
                "-D",
                alsa_device,
                "-f",
                "S16_LE",
                "-r",
                str(sample_rate),
                "-c",
                "1",
                "-t",
                "raw",
                "-q",
                "-",
            ]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while True:
                    chunk = proc.stdout.read(3200)  # 100 ms @ 16 kHz S16_LE mono
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.5)
                except Exception:
                    pass

        def log_message(self, fmt, *args):
            sys.stderr.write("[jetson-mic] " + (fmt % args) + "\n")

    return MicHandler


def main():
    parser = argparse.ArgumentParser(description="Lightweight DOFBOT USB Camera Mic HTTP PCM Relay")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=6501, help="HTTP audio port (default: 6501)")
    parser.add_argument("--device", default="plughw:2,0", help="ALSA capture device (default: plughw:2,0)")
    parser.add_argument("--rate", type=int, default=16000, help="Sample rate Hz (default: 16000)")
    args = parser.parse_args()

    server = ThreadedHTTPServer((args.host, args.port), make_handler(args.device, args.rate))
    print(
        f"DOFBOT Mic Relay listening on http://{args.host}:{args.port}/audio_feed (ALSA={args.device}, {args.rate}Hz S16_LE mono)"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
