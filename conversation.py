"""Turns OpenAI-style messages into Gemini chats: prompts, tools, continuing, other models, retries."""
import base64
import binascii
import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import uuid

from gemini_client import (AUTO, HERE, MODELS, NEON, ChatGone, Gemini, GeminiError, LoginNeeded, ModelUnavailable,
                           Refused)

CHATS_FILE = HERE / "chats.json"
DEFAULT_MODEL = "gemini-4-helium"
ANONYMOUS = "gemini-anonymous"
# Every model can also run tasks: gemini-task (auto), gemini-task-helium, gemini-task-neon-high, ...
TASK_MODELS = {"gemini-task" + m.removeprefix("gemini-auto").removeprefix("gemini-4"): m for m in MODELS}
ALL_MODELS = [*MODELS, ANONYMOUS, *TASK_MODELS]
TRIES = 3
RETRY_DELAY = 2


class BadRequest(ValueError):
    pass


class Reply:
    """What is known about one answer while it is made."""

    def __init__(self, requested):
        self.requested = requested
        self.task = requested in TASK_MODELS
        self.model = None  # the one used
        self.served_by = None  # the name Gemini reports
        self.ids = [None, None, None]  # chat, reply, candidate
        self.signed_in = True
        self.continued = False
        self.attempts = 0
        self.text = ""
        self.tool_calls = []

    @property
    def chat_id(self):
        """Signed-out chats cannot be opened again, so they have none."""
        return self.ids[0] if self.signed_in else None

    @property
    def fallback(self):
        """The model asked for, when another one answered."""
        asked = TASK_MODELS.get(self.requested, self.requested)
        return self.requested if self.model and self.model != asked else None


def other_models(model):
    """The model itself, then what to use when it is unavailable, keeping the thinking level."""
    order = [model]
    if MODELS[model][0] != AUTO:
        pair = ("neon", "helium") if MODELS[model][0] == NEON else ("helium", "neon")
        order.append(model.replace(*pair))
        order.append("gemini-auto")
    return order


# ── prompts ──

def _content(message):
    """A message's (text, [(image bytes, mime type)])."""
    content = message.get("content")
    if content is None:
        return "", []
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        raise BadRequest("content must be text or a list of parts")
    texts, images = [], []
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            texts.append(part.get("text", ""))
        elif kind == "image_url":
            url = part.get("image_url")
            url = url.get("url", "") if isinstance(url, dict) else url or ""
            match = re.match(r"data:(image/[\w.+-]+);base64,(.*)", url, re.DOTALL)
            if not match:
                raise BadRequest("send images as base64 data: URLs")
            try:
                images.append((base64.b64decode(match[2]), match[1]))
            except binascii.Error:
                raise BadRequest("an image is not valid base64") from None
        else:
            raise BadRequest(f"content of type {kind!r} is not supported")
    return "\n".join(texts), images


def _call_block(call):
    fn = call.get("function", {})
    args = fn.get("arguments") or "{}"
    return f'```tool_call\n{{"name": {json.dumps(fn.get("name"))}, "arguments": {args}}}\n```'


def _tool_intro(tools, choice):
    specs = [t.get("function", {}) for t in tools]
    text = ("# Tool use\n\nYou can call the tools below. To call one, output only this block, "
            'once per call:\n```tool_call\n{"name": "tool_name", "arguments": {...}}\n```\n'
            "You will get the result in the next message.\n\n"
            f"Available tools:\n{json.dumps(specs, ensure_ascii=False)}")
    if choice == "required":
        text += "\n\nYou must call at least one tool."
    elif isinstance(choice, dict):
        text += f'\n\nYou must call the tool "{choice.get("function", {}).get("name")}".'
    return text


def to_prompt(messages, tools=None, choice=None, names=None):
    """Flatten messages into (prompt, images). names maps tool call ids to tool names."""
    parts, images = [], []
    if tools:
        parts.append(_tool_intro(tools, choice))
    for m in messages:
        text, found = _content(m)
        images += found
        role = m.get("role", "user")
        if role in ("system", "developer"):
            parts.append(f"[System instruction]: {text}")
        elif role == "assistant":
            blocks = [_call_block(c) for c in m.get("tool_calls") or []]
            parts.append("\n".join(["[Assistant]: " + text, *blocks]))
        elif role == "tool":
            name = (names or {}).get(m.get("tool_call_id")) or m.get("name") or "tool"
            parts.append(f"[Tool result for {name}]:\n{text}")
        else:
            parts.append(text)
    if messages[-1].get("role") == "tool":
        parts.append("[Instruction]: Use the tool results above to answer, or call the next tool if needed.")
    return "\n\n".join(p for p in parts if p), images


def parse_tool_calls(text, tools):
    """Take calls of the given tools out of an answer: (remaining text, OpenAI tool_calls)."""
    known = {t.get("function", {}).get("name") for t in tools}
    calls = []

    def take(raw):
        try:
            data = json.loads(raw)
        except ValueError:
            return False
        if not isinstance(data, dict) or data.get("name") not in known:
            return False
        args = data.get("arguments", data.get("args", data.get("input", {})))
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function", "function": {
            "name": data["name"], "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
        return True

    rest = re.sub(r"```\w*[ \t]*\n(.*?)\n?```", lambda m: "" if take(m[1]) else m[0], text, flags=re.DOTALL)
    if not calls and take(rest.strip()):
        rest = ""
    return rest.strip(), calls


# ── continuing chats ──

def _args(value):
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value


def _identity(message):
    """What makes a message the same one when a client sends it again: not ids or spacing."""
    text, images = _content(message)
    calls = [[c.get("function", {}).get("name"), _args(c.get("function", {}).get("arguments"))]
             for c in message.get("tool_calls") or []]
    return [message.get("role") or "user", " ".join(text.split()),
            [hashlib.sha256(data).hexdigest() for data, _ in images], calls]


class ChatStore:
    """Finds the Gemini chat a client is continuing, since clients resend every message each time.

    A chat is found by a hash of its messages up to the last answer. Only ids and hashes are saved.
    """

    def __init__(self, path=CHATS_FILE):
        self.path = path
        self.lock = threading.Lock()
        try:
            self.chats = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.chats = {}  # {chat id: {"key", "ids", "task", "updated"}}

    def claim(self, key):
        """The ids of the chat with this history. It is given once, so a retry starts its own chat."""
        with self.lock:
            for chat in self.chats.values():
                if chat["key"] == key:
                    chat["key"] = None
                    return list(chat["ids"])
        return None

    def is_task(self, chat_id):
        with self.lock:
            return self.chats.get(chat_id, {}).get("task", False)

    def save(self, ids, key, task):
        with self.lock:
            self.chats[ids[0]] = {"key": key, "ids": ids, "task": task, "updated": int(time.time())}
            self._write()

    def forget(self, chat_id):
        with self.lock:
            if self.chats.pop(chat_id, None):
                self._write()

    def _write(self):
        for chat_id in sorted(self.chats, key=lambda c: self.chats[c]["updated"])[:-2000]:
            del self.chats[chat_id]
        new = self.path.with_suffix(".new")
        new.write_text(json.dumps(self.chats), encoding="utf-8")
        os.replace(new, self.path)


class Conversations:
    def __init__(self, account=None, anonymous=None, store=None):
        self.account = account or Gemini()
        self.anonymous = anonymous or Gemini(signed_in=False)
        self.store = store or ChatStore()

    def answer(self, reply, messages, tools=None, choice=None, chat_id=None, live=False):
        """Yield the whole answer so far as it grows, filling in reply.

        chat_id continues that chat with the newest messages, whatever history the client sent.
        live means each text is passed on at once, so the answer cannot be started again.
        """
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise BadRequest("messages must be a non-empty list")
        if choice == "none":
            tools = None
        names = {c.get("id"): c.get("function", {}).get("name")
                 for m in messages for c in m.get("tool_calls") or []}
        full = to_prompt(messages, tools, choice, names)
        if not full[0].strip() and not full[1]:
            raise BadRequest("the messages are empty")
        gemini, model = self._pick(reply)
        signed_in = reply.signed_in = gemini is self.account

        last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=-1)
        new, ids = messages[last + 1:], None
        if signed_in:
            gemini.get_session()  # so that gemini.email is known
        context = [gemini.email, reply.task, tools, choice]
        if chat_id:
            if not signed_in:
                raise BadRequest("continuing a chat needs cookies.txt")
            if self.store.is_task(chat_id) != reply.task:
                raise BadRequest("task models continue only task chats, and other models only other chats")
            if not new:
                raise BadRequest("there is no new message after the last answer")
            ids = gemini.last_ids(chat_id)
        elif signed_in and last >= 0 and new:
            ids = self.store.claim(self._key(context, messages[:last + 1]))
        newest = to_prompt(new, names=names) if ids else None

        done = False
        try:
            for text in self._send(gemini, reply, other_models(model), full, newest, ids, bool(chat_id), live):
                reply.text = text
                yield text
            if tools:
                reply.text, reply.tool_calls = parse_tool_calls(reply.text, tools)
            done = True
        finally:
            if signed_in and all(reply.ids):
                # An unfinished answer is remembered without a key: its history is not what the client saw.
                key = self._key(context, messages + [{
                    "role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls}]) if done else None
                self.store.save(reply.ids, key, reply.task)

    def _pick(self, reply):
        """Which visitor and model to start with."""
        if reply.requested == ANONYMOUS:
            return self.anonymous, "gemini-auto"
        if reply.task:
            return self.account, TASK_MODELS[reply.requested]
        model = reply.requested if reply.requested in MODELS else DEFAULT_MODEL
        try:
            self.account.get_session()
        except LoginNeeded:
            # Without any login, use what Gemini offers everyone. An expired one is an error to fix.
            if self.account.has_login():
                raise
            return self.anonymous, model
        return self.account, model

    @staticmethod
    def _key(context, messages):
        data = json.dumps([context, [_identity(m) for m in messages]], sort_keys=True)
        return hashlib.sha256(data.encode()).hexdigest()

    def _send(self, gemini, reply, models, full, newest, ids, must_continue, live):
        """Send until something answers: again after a failure, another model when one is unavailable."""
        failures = 0
        uploads = {}
        while True:
            reply.attempts += 1
            reply.ids, reply.served_by, reply.model = [None, None, None], None, models[0]
            if reply.requested == ANONYMOUS:
                reply.model = ANONYMOUS
            reply.continued = bool(ids)
            prompt, images = newest if ids else full
            started = False
            try:
                for image in images:
                    if image not in uploads:
                        uploads[image] = (gemini.upload(*image), image[1])
                for text in gemini.stream(prompt, models[0], reply, ids,
                                          [uploads[i] for i in images], reply.task):
                    started = started or bool(text)
                    yield text
                return
            except LoginNeeded:
                raise
            except ModelUnavailable:
                if len(models) == 1:
                    raise
                models = models[1:]
                continue
            except Refused as e:
                if ids and not must_continue:
                    ids = None  # start over in a new chat with the whole history
                    continue
                failure_is_safe = True
                failed = e
            except urllib.error.HTTPError as e:
                failure_is_safe = 400 <= e.code < 500
                failed = e
            except (GeminiError, OSError, http.client.HTTPException) as e:
                failure_is_safe = False
                failed = e
            failures += 1
            # A task may already have acted, so it is sent again only when nothing can have run.
            if (started and live) or failures >= TRIES or (reply.task and not failure_is_safe) or isinstance(failed, ChatGone):
                if isinstance(failed, GeminiError):
                    raise failed
                raise GeminiError(f"Could not reach Gemini: {failed or type(failed).__name__}") from failed
            time.sleep(RETRY_DELAY * failures)
            if isinstance(failed, urllib.error.HTTPError) and failed.code in (400, 401, 403):
                gemini.get_session(refresh=True)
