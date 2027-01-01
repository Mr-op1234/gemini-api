"""Talks to gemini.google.com the way its own web app does. Standard library only."""
import hashlib
import http.cookiejar
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).parent
COOKIE_FILE = HERE / "cookies.txt"
# The email of the account to use, since one cookie file can hold several signed-in accounts.
ACCOUNT_FILE = HERE / "account.txt"
BASE = "https://gemini.google.com"
USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36")

# Gemini's mode categories
HELIUM, NEON, AUTO = 1, 3, 6
# Thinking levels: (in the mode header, in the payload)
LOW, MEDIUM, HIGH = (1, 4), (4, 2), (2, 0)
# model name -> (category, thinking level)
MODELS = {
    "gemini-4-helium": (HELIUM, LOW),
    "gemini-4-helium-medium": (HELIUM, MEDIUM),
    "gemini-4-helium-high": (HELIUM, HIGH),
    "gemini-4-neon": (NEON, LOW),
    "gemini-4-neon-medium": (NEON, MEDIUM),
    "gemini-4-neon-high": (NEON, HIGH),
    "gemini-auto": (AUTO, LOW),
}
# Payload field and value that run a message as a task, which can act in the account's connected apps.
TASK_FIELD, TASK_MODE = 49, 40

# What Gemini says in place of an answer when something broke on its side
APOLOGIES = (
    "Sorry, something went wrong. Please try your request again.",
    "I encountered an error doing what you asked. Could you try again?",
    "I seem to be encountering an error. Can I try something else for you?",
)


class GeminiError(Exception):
    """Anything that went wrong at Gemini; the request may have been processed."""


class Refused(GeminiError):
    """Gemini turned the request down, so nothing ran."""


class ModelUnavailable(Refused):
    """This model cannot be used now; another one may work."""


class ChatGone(Refused):
    """The chat does not exist in this account."""


class LoginNeeded(GeminiError):
    """cookies.txt is missing, expired, or holds another account."""


def clean(text, final=False):
    """Drop what the web app would not show as text: its internal code tool, cards, follow-up chips.

    While streaming, an ending that may turn out to be one of these is held back.
    """
    text = re.sub(r"```\w+\?code_\w+&code_event_index=\d+\n.*?\n```(?:\n+|$)", "", text, flags=re.DOTALL)
    text = re.sub(r"http://googleusercontent\.com/card_content/\d+\n?", "", text)
    text = re.sub(r"\s*<FollowUp\b[^>]*?/>", "", text)
    if final:
        return text.strip()
    text = re.sub(r"```\w+\?.*\Z|`{1,3}\w*\Z|<(?:[A-Z][^>]*)?\Z|http\S*\Z", "", text, flags=re.DOTALL)
    return text.strip()


class Gemini:
    """One Gemini visitor: the account in cookies.txt, or (signed_in=False) nobody."""

    def __init__(self, signed_in=True):
        self.lock = threading.Lock()
        self.signed_in = signed_in
        self.email = None
        self.prefix = ""  # "/u/<n>": which of the signed-in accounts to use
        self.cookies_read = None  # cookies.txt's change time when it was last read or written
        self.session = None  # {"at", "bl", "modes", "push_id", "expires"}
        self._new_jar()

    def _new_jar(self):
        self.jar = http.cookiejar.MozillaCookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.jar))

    # ── signing in ──

    def _open(self, url, form=None, headers=None, timeout=180):
        h = {"User-Agent": USER_AGENT, **(headers or {})}
        data = None
        if form is not None:
            h.update({"Content-Type": "application/x-www-form-urlencoded;charset=UTF-8",
                      "Origin": BASE, "Referer": f"{BASE}{self.prefix}/app", "X-Same-Domain": "1"})
            if self.prefix:
                h["X-Goog-AuthUser"] = self.prefix.rsplit("/", 1)[1]
            sapisid = next((c.value for c in self.jar if c.name == "SAPISID"), None)
            if sapisid:
                ts = int(time.time())
                digest = hashlib.sha1(f"{ts} {sapisid} {BASE}".encode()).hexdigest()
                h["Authorization"] = f"SAPISIDHASH {ts}_{digest}"
            data = urllib.parse.urlencode(form).encode()
        return self.opener.open(urllib.request.Request(url, data=data, headers=h), timeout=timeout)

    @staticmethod
    def has_login():
        return COOKIE_FILE.exists()

    def _read_cookies(self):
        """Load cookies.txt at the start and whenever someone replaces it."""
        if not COOKIE_FILE.exists():
            raise LoginNeeded("No cookies.txt. See README.md for how to export it.")
        changed = COOKIE_FILE.stat().st_mtime_ns
        if changed == self.cookies_read:
            return
        self._new_jar()
        try:
            self.jar.load(str(COOKIE_FILE), ignore_discard=True, ignore_expires=True)
        except (http.cookiejar.LoadError, UnicodeDecodeError):
            raise LoginNeeded("cookies.txt is not in Netscape format. See README.md.") from None
        self.cookies_read, self.session, self.prefix = changed, None, ""

    def _save_cookies(self):
        """Google rotates some cookies; keep the newest ones for the next start."""
        new = COOKIE_FILE.with_suffix(".new.txt")
        self.jar.save(str(new), ignore_discard=True, ignore_expires=True)
        os.replace(new, COOKIE_FILE)
        self.cookies_read = COOKIE_FILE.stat().st_mtime_ns

    def _load_page(self):
        """Return the app page, as the account named in account.txt when there is one."""
        wanted = ACCOUNT_FILE.read_text(encoding="utf-8").strip().lower() if (
            self.signed_in and ACCOUNT_FILE.exists()) else ""
        for n in range(10 if wanted else 1):
            prefix = f"/u/{n}" if wanted else ""
            with self._open(f"{BASE}{prefix}/app", timeout=30) as r:
                page = r.read().decode("utf-8", "replace")
            found = re.search(r'"oPEP7c":"(.*?)"', page)
            self.email = found[1].lower() if found else None
            if not wanted or self.email == wanted:
                self.prefix = prefix
                return page
            if f"{prefix}/" not in r.url:
                break  # Google sends numbers past the last account back to the first
        raise LoginNeeded(f"{wanted} (from account.txt) is not signed in with this cookies.txt.")

    def get_session(self, refresh=False):
        """Read the page's tokens, then look up the ids of the models this account can use."""
        with self.lock:
            if self.signed_in:
                self._read_cookies()
            if self.session and not refresh and time.time() < self.session["expires"]:
                return self.session
            page = self._load_page()
            at = re.search(r'"SNlM0e":"(.*?)"', page)
            bl = re.search(r'"cfb2h":"(.*?)"', page)
            push_id = re.search(r'"qKIAYe":"(.*?)"', page)
            if not bl:
                raise GeminiError("Gemini's page has changed; this server needs an update.")
            if self.signed_in and not at:
                raise LoginNeeded("The login in cookies.txt has expired. Export it again; no restart needed.")
            s = {"at": {"at": json.loads(f'"{at[1]}"')} if at else {}, "bl": bl[1], "modes": {},
                 "push_id": push_id and push_id[1], "expires": time.time() + 1800}
            for mode in self._batch(s, "otAQ7b", [])[15]:  # GetUserStatus
                s["modes"].setdefault(mode[17], mode[0])
            if self.signed_in:
                self._save_cookies()
            self.session = s
            return s

    # ── the web app's own requests ──

    def _batch(self, s, name, args):
        """Send one request, once, and return its decoded answer."""
        query = urllib.parse.urlencode(
            {"rpcids": name, "source-path": "/app", "bl": s["bl"], "hl": "en", "rt": "c"})
        form = {"f.req": json.dumps([[[name, json.dumps(args), None, "generic"]]]), **s["at"]}
        with self._open(f"{BASE}{self.prefix}/_/BardChatUi/data/batchexecute?{query}", form, timeout=30) as r:
            for line in r.read().decode("utf-8", "replace").split("\n"):
                if f'"{name}"' not in line:
                    continue
                entry = json.loads(line)[0]
                if entry[2] is None and len(entry) > 5 and entry[5]:
                    if entry[5][0] == 5:
                        raise ChatGone("No such chat in this account.")
                    raise Refused(f"Gemini refused {name} (code {entry[5][0]}).")
                return json.loads(entry[2]) if entry[2] else []
        raise GeminiError(f"Gemini did not answer {name}.")

    def list_chats(self, limit=100):
        """The newest chats, pinned ones first."""
        chats = []
        for pinned in (1, 0):
            data = self._batch(self.get_session(), "MaZiqc", [limit, None, [pinned, None, 1]])  # ListConversations
            for c in (data[2] if len(data) > 2 else None) or []:
                updated = c[5][0] if len(c) > 5 and c[5] else None
                chats.append({"id": c[0], "title": c[1], "pinned": bool(pinned), "updated": updated})
        return chats[:limit]

    def _turns(self, chat_id, limit):
        """A chat's newest turns, newest first."""
        data = self._batch(self.get_session(), "hNvQHb",  # ListConversationTurns
                           [chat_id, limit, None, 1, [1], [4], None, 1])
        return (data[0] if data else None) or []

    def read_chat(self, chat_id, limit=20):
        """The messages of the chat's newest turns, oldest first."""
        messages = []
        for turn in reversed(self._turns(chat_id, limit)):
            messages.append({"role": "user", "content": turn[2][0][0]})
            try:
                messages.append({"role": "assistant", "content": clean(turn[3][0][0][1][0], final=True)})
            except (TypeError, IndexError):
                pass  # not answered (yet)
        return messages

    def last_ids(self, chat_id):
        """The [chat, reply, candidate] ids a new message needs to continue this chat."""
        turns = self._turns(chat_id, 1)
        try:
            return [chat_id, turns[0][0][1], turns[0][3][0][0][0]]
        except (TypeError, IndexError):
            raise ChatGone("This chat has no finished reply to continue from.") from None

    def rename_chat(self, chat_id, title):
        """Return whether the new title was read back."""
        self._batch(self.get_session(), "MUAZcd", [None, [["title"]], [chat_id, title]])  # UpdateConversation
        return any(c["id"] == chat_id and c["title"] == title for c in self.list_chats())

    def delete_chat(self, chat_id):
        """Return whether the chat was confirmed gone. Gemini has no undo for this."""
        self._batch(self.get_session(), "GzXR5e", [chat_id])  # DeleteConversation
        try:
            self._turns(chat_id, 1)
        except ChatGone:
            return True
        return False

    def upload(self, data, mime):
        """Upload an image and return the reference a message needs."""
        headers = {"User-Agent": USER_AGENT, "Push-ID": self.get_session()["push_id"] or "",
                   "X-Tenant-Id": "bard-storage", "X-Goog-Upload-Protocol": "resumable"}
        start = urllib.request.Request("https://content-push.googleapis.com/upload/", data=b"", headers={
            **headers, "X-Goog-Upload-Command": "start", "X-Goog-Upload-Header-Content-Length": str(len(data)),
            "X-Goog-Upload-Header-Content-Type": mime})
        with self.opener.open(start, timeout=30) as r:
            url = r.headers["X-Goog-Upload-URL"]
        send = urllib.request.Request(url, data=data, headers={
            **headers, "X-Goog-Upload-Command": "upload, finalize", "X-Goog-Upload-Offset": "0",
            "Content-Type": "application/octet-stream"})
        with self.opener.open(send, timeout=60) as r:
            ref = r.read().decode().strip()
        if not ref.startswith("/"):
            raise GeminiError("Gemini did not accept the image.")
        return ref

    def stream(self, prompt, model, reply, ids=None, files=(), task=False):
        """Send one message and yield the whole text so far, cleaned.

        Fills reply.served_by and reply.ids as Gemini reports them.
        files holds (upload reference, mime type) pairs; ids continues a chat.
        """
        s = self.get_session()
        category, (level, think) = MODELS[model]
        if category not in s["modes"]:
            raise ModelUnavailable(f"Gemini does not offer {model} here.")
        inner = [None] * 102
        refs = [[[ref, 1, None, mime], f"image{n}"] for n, (ref, mime) in enumerate(files, 1)] or None
        inner[0] = [prompt, 0, None, refs, None, None, 0]
        inner[1] = ["en"]
        inner[2] = [*(ids or ["", "", ""]), None, None, None, None, None, None, ""]
        inner[6], inner[7], inner[10], inner[11] = [0], 1, 1, 0
        inner[17], inner[18], inner[27], inner[30] = [[think]], 0, 1, [4]
        inner[41], inner[53], inner[59], inner[61] = [2], 0, str(uuid.uuid4()), []
        inner[68], inner[79], inner[80] = 1, category, level
        if task:
            inner[TASK_FIELD] = TASK_MODE
        ext = [None] * 16
        ext[0], ext[4], ext[8], ext[14], ext[15] = 1, s["modes"][category], [4], category, level
        query = urllib.parse.urlencode(
            {"bl": s["bl"], "hl": "en", "_reqid": int(time.time()) % 1000000, "rt": "c"})
        latest = ""
        with self._open(
                f"{BASE}{self.prefix}/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate?{query}",
                {"f.req": json.dumps([None, json.dumps(inner)]), **s["at"]},
                {"x-goog-ext-525001261-jspb": json.dumps(ext)},
                # Gemini sometimes goes silent for good; a task may just be working.
                timeout=600 if task else 120) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace")
                if '"wrb.fr"' not in line:
                    continue
                try:
                    entry = json.loads(line)[0]
                except (ValueError, IndexError):
                    continue
                # An error has no answer beside it; the same words inside an answer are just text.
                refusal = not entry[2] and re.search(r"BardErrorInfo\W+(\d+)", line)
                if refusal and latest:
                    raise GeminiError(f"Gemini stopped midway (code {refusal[1]}).")
                if refusal:
                    raise {
                        "1097": ChatGone("The chat to continue no longer exists."),
                        "1037": ModelUnavailable(f"The usage limit for {model} is reached."),
                        "1050": ModelUnavailable(f"{model} cannot continue this chat."),
                        "1052": ModelUnavailable(f"{model} is not available."),
                    }.get(refusal[1], Refused(f"Gemini refused the request (code {refusal[1]})."))
                data = json.loads(entry[2]) if entry[2] else None
                if not isinstance(data, list):
                    continue
                for i, value in enumerate((data[1] if len(data) > 1 else None) or []):
                    if i < 2 and value:
                        reply.ids[i] = value
                if len(data) > 42 and isinstance(data[42], str) and data[42]:
                    reply.served_by = data[42]
                try:
                    reply.ids[2] = data[4][0][0] or reply.ids[2]
                    text = data[4][0][1][0]
                except (TypeError, IndexError):
                    continue
                if isinstance(text, str) and text:
                    latest = text
                    text = clean(text)
                    if not any(a.startswith(text) for a in APOLOGIES):
                        yield text
        latest = clean(latest, final=True)
        if not latest or latest in APOLOGIES:
            raise GeminiError("Gemini had a temporary error and gave no answer.")
        yield latest
