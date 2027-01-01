"""OpenAI and Anthropic compatible API for Gemini, using your own gemini.google.com login.

Run:  python gemini_api.py
See README.md. Needs only the Python standard library.
"""
import argparse
import hmac
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address

from conversation import ALL_MODELS, DEFAULT_MODEL, TASK_MODELS, BadRequest, Conversations, Reply, to_prompt
from gemini_client import HERE, ChatGone, GeminiError, LoginNeeded

KEY_FILE = HERE / "api_key.txt"
OUTPUTS_FILE = HERE / "outputs.jsonl"
MAX_BODY = 50_000_000


class Outputs:
    """A record of every answer, newest last, in outputs.jsonl."""

    MAX_BYTES = 20_000_000

    def __init__(self, path=OUTPUTS_FILE, save_text=True):
        self.path, self.save_text = path, save_text
        self.lock = threading.Lock()

    def add(self, record):
        if not self.save_text:
            record = {k: v for k, v in record.items() if k not in ("output", "tool_calls")}
        with self.lock:
            if self.path.exists() and self.path.stat().st_size > self.MAX_BYTES:
                os.replace(self.path, self.path.with_suffix(".old.jsonl"))
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def read(self):
        with self.lock:
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            except FileNotFoundError:
                return []
        records = []
        for line in lines:
            try:
                records.append(json.loads(line))
            except ValueError:
                pass  # a line cut short when the computer stopped
        return records

    def summary(self):
        """Counts per model that answered."""
        models = {}
        for r in self.read():
            m = models.setdefault(r["served_by"] or r["model"] or "none", {
                "answers": 0, "failed": 0, "fallbacks": 0, "retried": 0, "seconds": 0.0})
            m["failed" if r["error"] else "answers"] += 1
            m["fallbacks"] += bool(r["fallback_from"])
            m["retried"] += r["attempts"] > 1
            m["seconds"] = round(m["seconds"] + r["seconds"], 1)
        return models


# ── Anthropic's format ──

def from_anthropic(req):
    """An Anthropic request's (messages, tools, tool choice) in OpenAI's format."""
    def text_of(content):
        if isinstance(content, str):
            return content
        return "\n".join(b.get("text", "") for b in content or [] if b.get("type") == "text")

    messages = []
    if req.get("system"):
        messages.append({"role": "system", "content": text_of(req["system"])})
    for m in req.get("messages") or []:
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m.get("role"), "content": content})
            continue
        parts, calls = [], []
        for b in content or []:
            kind = b.get("type")
            if kind == "text":
                parts.append({"type": "text", "text": b.get("text", "")})
            elif kind == "image":
                src = b.get("source", {})
                if src.get("type") != "base64":
                    raise BadRequest("send images as base64")
                parts.append({"type": "image_url", "image_url": {
                    "url": f"data:{src.get('media_type')};base64,{src.get('data')}"}})
            elif kind == "tool_use":
                calls.append({"id": b.get("id"), "type": "function", "function": {
                    "name": b.get("name"), "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False)}})
            elif kind == "tool_result":
                messages.append({"role": "tool", "tool_call_id": b.get("tool_use_id"),
                                 "content": text_of(b.get("content"))})
            elif kind not in ("thinking", "redacted_thinking"):
                raise BadRequest(f"content of type {kind!r} is not supported")
        if parts or calls:
            messages.append({"role": m.get("role"), "content": parts, "tool_calls": calls})
    tools = [{"type": "function", "function": {
        "name": t.get("name"), "description": t.get("description", ""), "parameters": t["input_schema"]}}
        for t in req.get("tools") or [] if t.get("input_schema")]
    choice = req.get("tool_choice") or {}
    choice = {"any": "required", "none": "none",
              "tool": {"function": {"name": choice.get("name")}}}.get(choice.get("type"), "auto")
    return messages, tools, choice


def tokens(text):
    """A rough count; Gemini's web app does not report one."""
    return (len(text) + 3) // 4


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write(f"[{time.strftime('%H:%M:%S')}] {self.client_address[0]} {fmt % args}\n")

    # ── plumbing ──

    def _headers(self, status, kind, length=None):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Access-Control-Allow-Origin", "*")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def _json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self._headers(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _error(self, status, message):
        kind = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
                404: "not_found_error"}.get(status, "api_error")
        # "type" makes this an Anthropic error as well; OpenAI clients read only "error".
        self._json(status, {"type": "error", "error": {"type": kind, "message": message}})

    def _event(self, data, name=None):
        head = f"event: {name}\n" if name else ""
        self.wfile.write(f"{head}data: {json.dumps(data, ensure_ascii=False)}\n\n".encode())
        self.wfile.flush()

    def _authorized(self):
        given = self.headers.get("x-api-key") or self.headers.get("Authorization", "").removeprefix("Bearer ")
        if hmac.compare_digest(given.encode(), self.server.key.encode()):
            return True
        self._error(401, "Wrong API key. It is in api_key.txt, next to gemini_api.py.")
        return False

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self.close_connection = True
            raise BadRequest("the request is too large")
        try:
            req = json.loads(self.rfile.read(length))
        except ValueError:
            raise BadRequest("the body is not valid JSON") from None
        if not isinstance(req, dict):
            raise BadRequest("the body must be a JSON object")
        return req

    def _run(self, action):
        """Run a route and answer its errors."""
        self.started = False  # whether an event stream has begun
        try:
            if self._authorized():
                action(self.path.split("?", 1)[0].rstrip("/"))
        except ConnectionError:
            self.close_connection = True  # the client went away
        except Exception as e:
            status = (400 if isinstance(e, BadRequest) else 401 if isinstance(e, LoginNeeded) else
                      404 if isinstance(e, ChatGone) else 502 if isinstance(e, (GeminiError, OSError)) else 500)
            self.log_message("error: %s", f"{type(e).__name__}: {e}")
            message = str(e) if status != 500 else f"{type(e).__name__}: {e}"
            if self.started:
                self._event({"type": "error", "error": {"type": "api_error", "message": message}}, "error")
            else:
                self._error(status, message)

    # ── routes ──

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, PATCH, DELETE")
        self.send_header("Access-Control-Allow-Headers", self.headers.get("Access-Control-Request-Headers", "*"))
        self.end_headers()

    def do_GET(self):
        if self.path == "/":
            return self._json(200, {"status": "ok"})
        self._run(self._get)

    def _get(self, path):
        if path == "/v1/models":
            self._json(200, {"object": "list", "has_more": False, "data": [
                {"id": m, "object": "model", "type": "model", "display_name": m, "created": 0,
                 "owned_by": "google"} for m in ALL_MODELS]})
        elif path == "/v1/chats":
            self._json(200, {"object": "list", "data": self.server.talks.account.list_chats()})
        elif path.startswith("/v1/chats/"):
            chat_id = self._chat_id(path)
            self._json(200, {"id": chat_id, "messages": self.server.talks.account.read_chat(chat_id)})
        elif path == "/v1/outputs":
            records = self.server.outputs.read()[-100:][::-1]
            self._json(200, {"object": "list", "models": self.server.outputs.summary(), "data": [
                {k: v for k, v in r.items() if k not in ("output", "tool_calls")} for r in records]})
        elif path.startswith("/v1/outputs/"):
            found = [r for r in self.server.outputs.read() if r["id"] == path.rsplit("/", 1)[1]]
            self._json(200, found[0]) if found else self._error(404, "No such output")
        else:
            self._error(404, "Not found")

    def do_POST(self):
        self._run(self._post)

    def _post(self, path):
        if path == "/v1/chat/completions":
            self._openai(self._body())
        elif path == "/v1/messages":
            self._anthropic(self._body())
        elif path == "/v1/messages/count_tokens":
            messages, tools, choice = from_anthropic(self._body())
            if not messages:
                raise BadRequest("messages must be a non-empty list")
            self._json(200, {"input_tokens": tokens(to_prompt(messages, tools, choice)[0])})
        else:
            self._error(404, "Not found")

    def do_PATCH(self):
        self._run(self._rename)

    def _rename(self, path):
        title = self._body().get("title")
        if not isinstance(title, str) or not title.strip():
            raise BadRequest('send {"title": "new name"}')
        chat_id = self._chat_id(path, write=True)
        if chat_id:
            applied = self.server.talks.account.rename_chat(chat_id, title.strip())
            self._json(200, {"id": chat_id, "title": title.strip(), "applied": applied})

    def do_DELETE(self):
        self._run(self._delete)

    def _delete(self, path):
        chat_id = self._chat_id(path, write=True)
        if chat_id:
            applied = self.server.talks.account.delete_chat(chat_id)
            if applied:
                self.server.talks.store.forget(chat_id)
            self._json(200, {"id": chat_id, "applied": applied})

    def _chat_id(self, path, write=False):
        match = re.fullmatch(r"/v1/chats/(c_[0-9a-f]+)", path)
        if not match:
            raise BadRequest("the address must be /v1/chats/<chat id>, such as c_0123456789abcdef")
        if write and not self.server.allow_writes:
            self._error(403, "Renaming and deleting are off. Start the server with --allow-writes.")
            return None
        return match[1]

    # ── answers ──

    def _answer(self, req, prefix, messages, tools, choice, on_text=None):
        """Get one answer and record it. on_text(reply, new text) is called as it grows."""
        model = req.get("model") or DEFAULT_MODEL
        chat_id = req.get("chat_id")
        if chat_id is not None and not re.fullmatch(r"c_[0-9a-f]+", str(chat_id)):
            raise BadRequest("chat_id must look like c_0123456789abcdef")
        if model in TASK_MODELS and not ip_address(self.client_address[0]).is_loopback:
            raise BadRequest("task models can be used only on the computer running this server")
        reply = Reply(model)
        reply.id = prefix + uuid.uuid4().hex[:24]
        begun, error, sent = time.time(), None, ""
        try:
            for text in self.server.talks.answer(reply, messages, tools, choice, chat_id, live=bool(on_text)):
                if on_text and text != sent and not sent.startswith(text):
                    if not text.startswith(sent):
                        raise GeminiError("Gemini rewrote its answer midway. Ask again without streaming.")
                    on_text(reply, text[len(sent):])
                    sent = text
            return reply
        except ConnectionError as e:
            error = "the connection was lost"
            raise e
        except BadRequest:
            begun = None  # nothing was sent, so there is nothing to record
            raise
        except Exception as e:
            error = str(e)
            raise
        finally:
            if begun:
                self.server.outputs.add({
                    "id": reply.id, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(begun)),
                    "endpoint": self.path.split("?", 1)[0], "requested_model": model, "model": reply.model,
                    "served_by": reply.served_by, "fallback_from": reply.fallback, "task": reply.task,
                    "chat_id": reply.chat_id, "continued": reply.continued, "attempts": reply.attempts,
                    "seconds": round(time.time() - begun, 1), "error": error, "output": reply.text,
                    "tool_calls": reply.tool_calls})
                self.log_message("%s", f"{model} -> {reply.served_by or reply.model}"
                                 f"{' (fallback)' if reply.fallback else ''}, {reply.attempts} tries, "
                                 f"{time.time() - begun:.1f}s{', failed' if error else ''}")

    @staticmethod
    def _facts(reply):
        """What this API adds to the standard formats."""
        return {"served_by": reply.served_by, "fallback_from": reply.fallback, "chat_id": reply.chat_id,
                "continued": reply.continued, "attempts": reply.attempts}

    def _start_stream(self):
        self.close_connection = True
        self._headers(200, "text/event-stream; charset=utf-8")
        self.started = True

    def _openai(self, req):
        messages, tools, choice = req.get("messages"), req.get("tools"), req.get("tool_choice")
        created = int(time.time())

        def chunk(reply, delta, finish=None, **more):
            self._event({"id": reply.id, "object": "chat.completion.chunk", "created": created,
                         "model": reply.model, **more,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

        def on_text(reply, new):
            if not self.started:
                self._start_stream()
                chunk(reply, {"role": "assistant", "content": ""})
            chunk(reply, {"content": new})

        stream = bool(req.get("stream"))
        # With tools the answer may be a call, which is known only at the end.
        live = stream and (not tools or choice == "none")
        reply = self._answer(req, "chatcmpl-", messages, tools, choice, on_text if live else None)
        finish = "tool_calls" if reply.tool_calls else "stop"
        said = tokens(reply.text + json.dumps(reply.tool_calls or ""))
        asked = tokens(json.dumps(messages, ensure_ascii=False))
        usage = {"prompt_tokens": asked, "completion_tokens": said, "total_tokens": asked + said}
        if stream:
            if not live:
                if reply.text:
                    on_text(reply, reply.text)
                elif not self.started:
                    self._start_stream()
                    chunk(reply, {"role": "assistant", "content": None})
                if reply.tool_calls:
                    chunk(reply, {"tool_calls": [{"index": i, **c} for i, c in enumerate(reply.tool_calls)]})
            chunk(reply, {}, finish, usage=usage, **self._facts(reply))
            self.wfile.write(b"data: [DONE]\n\n")
            return
        message = {"role": "assistant", "content": reply.text or None}
        if reply.tool_calls:
            message["tool_calls"] = reply.tool_calls
        self._json(200, {"id": reply.id, "object": "chat.completion", "created": created, "model": reply.model,
                         "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                         "usage": usage, **self._facts(reply)})

    def _anthropic(self, req):
        messages, tools, choice = from_anthropic(req)
        asked = tokens(json.dumps(messages, ensure_ascii=False))

        def message(reply, **more):
            return {"id": reply.id, "type": "message", "role": "assistant", "model": reply.model,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": asked, "output_tokens": 0}, **more}

        def begin(reply):
            self._start_stream()
            self._event({"type": "message_start", "message": message(reply)}, "message_start")

        def block(index, start, *deltas):
            self._event({"type": "content_block_start", "index": index, "content_block": start}, "content_block_start")
            for d in deltas:
                self._event({"type": "content_block_delta", "index": index, "delta": d}, "content_block_delta")

        def on_text(reply, new):
            if not self.started:
                begin(reply)
                block(0, {"type": "text", "text": ""})
            self._event({"type": "content_block_delta", "index": 0,
                         "delta": {"type": "text_delta", "text": new}}, "content_block_delta")

        stream = bool(req.get("stream"))
        live = stream and (not tools or choice == "none")
        reply = self._answer(req, "msg_", messages, tools, choice, on_text if live else None)
        uses = []
        for c in reply.tool_calls:
            try:
                args = json.loads(c["function"]["arguments"])
            except ValueError:
                args = {"input": c["function"]["arguments"]}
            uses.append({"type": "tool_use", "id": "toolu_" + c["id"].removeprefix("call_"),
                         "name": c["function"]["name"], "input": args})
        stop = "tool_use" if uses else "end_turn"
        said = tokens(reply.text + json.dumps(uses or ""))
        if stream:
            if not live:
                begin(reply)
                if reply.text:
                    block(0, {"type": "text", "text": ""}, {"type": "text_delta", "text": reply.text})
            count = int(bool(reply.text))
            if count:
                self._event({"type": "content_block_stop", "index": 0}, "content_block_stop")
            for i, use in enumerate(uses, count):
                block(i, {**use, "input": {}},
                      {"type": "input_json_delta", "partial_json": json.dumps(use["input"], ensure_ascii=False)})
                self._event({"type": "content_block_stop", "index": i}, "content_block_stop")
            self._event({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
                         "usage": {"output_tokens": said}, **self._facts(reply)}, "message_delta")
            self._event({"type": "message_stop"}, "message_stop")
            return
        content = ([{"type": "text", "text": reply.text}] if reply.text else []) + uses
        self._json(200, message(reply, content=content, stop_reason=stop, **self._facts(reply),
                                usage={"input_tokens": asked, "output_tokens": said}))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this would let two servers share one port and split the requests.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address, key, talks=None, outputs=None, allow_writes=False):
        super().__init__(address, Handler)
        self.key, self.allow_writes = key, allow_writes
        self.talks = talks or Conversations()
        self.outputs = outputs or Outputs()


def load_key():
    """The key clients must send: made on the first start, and yours to change."""
    if not KEY_FILE.exists():
        KEY_FILE.write_text("sk-" + secrets.token_urlsafe(24) + "\n", encoding="utf-8")
    key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        sys.exit("api_key.txt is empty. Put a key in it, or delete it to get a new one.")
    return key


def main():
    parser = argparse.ArgumentParser(description="OpenAI and Anthropic compatible API for Gemini")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0 lets other devices on your network use it, with the API key")
    parser.add_argument("--allow-writes", action="store_true", help="let clients rename and delete chats")
    parser.add_argument("--no-save-outputs", action="store_true", help="track answers without keeping their text")
    args = parser.parse_args()
    try:
        server = Server((args.host, args.port), load_key(), outputs=Outputs(save_text=not args.no_save_outputs),
                        allow_writes=args.allow_writes)
    except OSError as e:
        sys.exit(f"Cannot use port {args.port}: {e}\nTry another one with --port.")
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"OpenAI base URL:     http://{shown}:{args.port}/v1")
    print(f"Anthropic base URL:  http://{shown}:{args.port}")
    print(f"API key:             in {KEY_FILE}")
    if args.host == "0.0.0.0":
        print(f"Other devices:       http://{socket.gethostname()}:{args.port}")
    try:
        server.talks.account.get_session()
        print(f"Signed in as:        {server.talks.account.email}", flush=True)
    except (GeminiError, OSError) as e:
        print(f"Not signed in:       {e}\n                     "
              + ("Requests will fail until this is fixed." if server.talks.account.has_login()
                 else "Answers come from Gemini's signed-out model."), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
