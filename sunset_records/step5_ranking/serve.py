"""Serve the multi-participant sunset ranking application."""
import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from image_data import OUTPUT
from store import Rejected, action, connect, ensure_undo_schema, participant, state

PAGE = Path(__file__).with_name("index.html")


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def json(self, data, status=200):
        self.reply(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def user(self, db):
        value = self.headers.get("Authorization", "")
        if value.startswith("Bearer "):
            return participant(db, value.removeprefix("Bearer "))

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        image = re.fullmatch(r"/api/image/(\d{1,8})", path)
        if not image and path != "/api/state":
            self.json({"error": "找不到页面。"}, 404)
            return
        directory = self.server.directory
        try:
            with connect(directory / "ranking.sqlite3") as db:
                user = self.user(db)
                if not user:
                    self.json({"error": "请使用分配给你的邀请链接。"}, 401)
                    return
                if image:
                    number = int(image.group(1))
                    assigned = db.execute("""
                        SELECT 1 FROM views v JOIN rounds r ON r.id=v.round
                        WHERE r.participant=? AND v.image=? LIMIT 1
                    """, (user, number)).fetchone()
                else:
                    db.execute("BEGIN IMMEDIATE")
                    result = state(db, user)
            if image:
                file = directory / "thumbnails" / f"{number}.jpg"
                if assigned and file.is_file():
                    self.reply(200, file.read_bytes(), "image/jpeg")
                else:
                    self.json({"error": "图片不可用。"}, 404)
            else:
                self.json(result)
        except Rejected as exc:
            self.json({"error": str(exc)}, 409)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        if urlsplit(self.path).path != "/api/action":
            self.json({"error": "找不到页面。"}, 404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError
        except (ValueError, UnicodeError):
            self.json({"error": "请求数据无效。"}, 400)
            return
        try:
            with connect(self.server.directory / "ranking.sqlite3") as db:
                user = self.user(db)
                if not user:
                    self.json({"error": "请使用分配给你的邀请链接。"}, 401)
                    return
                db.execute("BEGIN IMMEDIATE")
                result = action(db, user, payload)
            self.json(result)
        except Rejected as exc:
            self.json({"error": str(exc)}, 409)
        except (BrokenPipeError, ConnectionResetError):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUTPUT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8095)
    args = parser.parse_args()
    if not (args.directory / "ranking.sqlite3").is_file():
        parser.error("请先运行 prepare.py 生成评分任务")
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.directory = args.directory.resolve()
        ensure_undo_schema(server.directory / "ranking.sqlite3")
        print(f"http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
