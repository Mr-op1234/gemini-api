"""Offline tests: python -m unittest. No login needed and nothing is sent to Gemini."""
import contextlib
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import conversation
import gemini_api
import gemini_client
from gemini_client import ChatGone, GeminiError, LoginNeeded, ModelUnavailable, Refused, clean

conversation.RETRY_DELAY = 0
TOOLS = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
CALL = '```tool_call\n{"name": "weather", "arguments": {"city": "Goa"}}\n```'


class FakeGemini:
    """Plays a script: each item is an answer, or an exception to raise."""

    def __init__(self, login=True):
        self.login, self.email = login, "me@example.com" if login else None
        self.script, self.sent, self.deleted = [], [], []

    def has_login(self):
        return self.login

    def get_session(self, refresh=False):
        if not self.login:
            raise LoginNeeded("No cookies.txt.")

    def stream(self, prompt, model, reply, ids=None, files=(), task=False):
        self.get_session()
        self.sent.append({"prompt": prompt, "model": model, "ids": ids, "files": files, "task": task})
        step = self.script.pop(0) if self.script else "ok"
        if isinstance(step, Exception):
            raise step
        n = len(self.sent)
        reply.ids[:] = [ids[0] if ids else f"c_{n}", f"r_{n}", f"rc_{n}"]
        reply.served_by = model.upper()
        for part in step if isinstance(step, list) else [step]:
            if isinstance(part, Exception):
                raise part
            yield part

    def upload(self, data, mime):
        return "/ref"

    def last_ids(self, chat_id):
        return [chat_id, "r_x", "rc_x"]

    def list_chats(self):
        return [{"id": "c_1", "title": "t"}]

    def rename_chat(self, chat_id, title):
        return True

    def delete_chat(self, chat_id):
        self.deleted.append(chat_id)
        return True


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.start()

    def start(self, login=True, **options):
        self.g, self.anon = FakeGemini(login), FakeGemini()
        store = conversation.ChatStore(self.folder / "chats.json")
        self.server = gemini_api.Server(
            ("127.0.0.1", 0), "sk-test", conversation.Conversations(self.g, self.anon, store),
            gemini_api.Outputs(self.folder / "outputs.jsonl"), **options)
        gemini_api.Handler.log_message = lambda *a: None
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, path, body=None, method=None, key="sk-test"):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.server.server_port}{path}", method=method,
            data=json.dumps(body).encode() if body is not None else None, headers={"Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                raw, status = r.read().decode(), r.status
        except urllib.error.HTTPError as e:
            with e:
                raw, status = e.read().decode(), e.code
        if raw.startswith(("data:", "event:")):
            lines = [x[6:] for x in raw.split("\n") if x.startswith("data: ")]
            return status, [json.loads(x) for x in lines if x != "[DONE]"]
        return status, json.loads(raw)

    def chat(self, messages="hi", model="gemini-4-neon", **more):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        return self.call("/v1/chat/completions", {"model": model, "messages": messages, **more})

    def claude(self, messages="hi", **more):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        return self.call("/v1/messages", {"model": "gemini-4-neon", "max_tokens": 9, "messages": messages, **more})


class Access(Case):
    def test_key_is_required(self):
        for path in ("/v1/models", "/v1/chats", "/v1/outputs"):
            self.assertEqual(self.call(path, key="wrong")[0], 401)
        self.assertEqual(self.call("/v1/models")[0], 200)

    def test_bad_requests_send_nothing(self):
        for body in ({}, {"messages": []}, {"messages": "x"}, {"messages": [{"role": "user", "content": ""}]},
                     {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x"}}]}]},
                     {"messages": [{"role": "user", "content": "x"}], "chat_id": "../x"}):
            self.assertEqual(self.call("/v1/chat/completions", body)[0], 400, body)
        self.assertEqual(self.g.sent, [])
        self.assertEqual(self.call("/v1/outputs")[1]["data"], [])

    def test_writes_are_off_by_default(self):
        self.assertEqual(self.call("/v1/chats/c_1", method="DELETE")[0], 403)
        self.assertEqual(self.call("/v1/chats/c_1", {"title": "x"}, "PATCH")[0], 403)
        self.assertEqual(self.g.deleted, [])

    def test_writes_when_allowed(self):
        self.start(allow_writes=True)
        self.assertTrue(self.call("/v1/chats/c_1", method="DELETE")[1]["applied"])
        self.assertTrue(self.call("/v1/chats/c_1", {"title": "x"}, "PATCH")[1]["applied"])
        self.assertEqual(self.call("/v1/chats/all", method="DELETE")[0], 400)
        self.assertEqual(self.g.deleted, ["c_1"])


class Retries(Case):
    def test_failure_is_retried(self):
        self.g.script = [GeminiError("x"), ConnectionResetError(), "fine"]
        status, r = self.chat()
        self.assertEqual((status, r["choices"][0]["message"]["content"], r["attempts"]), (200, "fine", 3))

    def test_gives_up_with_an_answer_to_the_client(self):
        self.g.script = [ConnectionResetError()] * 3
        self.assertEqual(self.chat()[0], 502)
        self.assertEqual(len(self.g.sent), 3)

    def test_not_retried_once_text_was_streamed(self):
        self.g.script = [["Hel", GeminiError("cut")]]
        events = self.chat(stream=True)[1]
        self.assertEqual(len(self.g.sent), 1)
        self.assertEqual(events[-1]["error"]["message"], "cut")

    def test_half_an_answer_is_retried_when_not_streaming(self):
        self.g.script = [["Hel", GeminiError("cut")], "Hello"]
        self.assertEqual(self.chat()[1]["choices"][0]["message"]["content"], "Hello")

    def test_apology_is_an_error_and_never_shown(self):
        def line(text):
            data = json.dumps([None, ["c_1", "r_1"], None, None, [["rc_1", [text]]]])
            return json.dumps([["wrb.fr", None, data]]).encode()
        g = gemini_client.Gemini(signed_in=False)
        g.session = {"at": {}, "bl": "b", "modes": {1: "id"}, "push_id": None, "expires": float("inf")}
        reply = conversation.Reply("gemini-4-helium")
        shown = []
        g._open = lambda *a, **k: contextlib.nullcontext([line("Sorry, something"), line(gemini_client.APOLOGIES[0])])
        with self.assertRaises(GeminiError):
            shown.extend(g.stream("x", "gemini-4-helium", reply))
        self.assertEqual(shown, [])
        g._open = lambda *a, **k: contextlib.nullcontext([line("Sorry"), line("Sorry, I cannot.")])
        self.assertEqual(list(g.stream("x", "gemini-4-helium", reply))[-1], "Sorry, I cannot.")

    def test_expired_login_is_an_error(self):
        self.g.script = [LoginNeeded("expired")]
        self.assertEqual(self.chat()[0], 401)
        self.assertEqual(len(self.g.sent), 1)


class OtherModels(Case):
    def test_next_model_is_used_and_reported(self):
        self.g.script = [ModelUnavailable("limit"), "hi"]
        r = self.chat(model="gemini-4-neon-high")[1]
        self.assertEqual((r["model"], r["fallback_from"]), ("gemini-4-helium-high", "gemini-4-neon-high"))

    def test_all_unavailable(self):
        self.g.script = [ModelUnavailable("limit")] * 3
        self.assertEqual(self.chat()[0], 502)
        self.assertEqual([s["model"] for s in self.g.sent], ["gemini-4-neon", "gemini-4-helium", "gemini-auto"])

    def test_unknown_model_uses_the_default(self):
        r = self.chat(model="gpt-9")[1]
        self.assertEqual((r["model"], r["fallback_from"]), ("gemini-4-helium", "gpt-9"))

    def test_no_fallback_is_reported_as_none(self):
        self.assertIsNone(self.chat()[1]["fallback_from"])
        self.assertIsNone(self.chat(model="gemini-task")[1]["fallback_from"])

    def test_without_login_uses_signed_out_gemini(self):
        self.start(login=False)
        self.anon.script = [ModelUnavailable("x"), ModelUnavailable("x"), "hi"]
        r = self.chat()[1]
        self.assertEqual((r["model"], r["fallback_from"]), ("gemini-auto", "gemini-4-neon"))
        self.assertIsNone(r["chat_id"])
        self.assertEqual(self.chat(model="gemini-task")[0], 401)  # tasks need the account


class Continuing(Case):
    def history(self, *texts):
        return [{"role": ("user", "assistant")[i % 2], "content": t} for i, t in enumerate(texts)]

    def test_only_the_new_message_is_sent(self):
        self.g.script = ["one"]
        self.chat("a")
        r = self.chat(self.history("a", "one", "b"))[1]
        self.assertEqual((self.g.sent[1]["prompt"], self.g.sent[1]["ids"]), ("b", ["c_1", "r_1", "rc_1"]))
        self.assertTrue(r["continued"])

    def test_edited_or_repeated_history_starts_a_new_chat(self):
        self.g.script = ["one"]
        self.chat("a")
        self.chat(self.history("a", "changed", "b"))
        self.chat(self.history("a", "one", "b"))
        self.chat(self.history("a", "one", "other"))
        self.assertEqual([bool(s["ids"]) for s in self.g.sent], [False, False, True, False])
        self.assertIn("[Assistant]: one", self.g.sent[3]["prompt"])

    def test_deleted_chat_starts_over_with_the_history(self):
        self.g.script = ["one", ChatGone("gone"), "two"]
        self.chat("a")
        r = self.chat(self.history("a", "one", "b"))[1]
        self.assertFalse(r["continued"])
        self.assertIn("[Assistant]: one", self.g.sent[2]["prompt"])

    def test_survives_a_restart(self):
        self.g.script = ["one"]
        self.chat("a")
        self.start()
        self.chat(self.history("a", "one", "b"))
        self.assertEqual(self.g.sent[0]["ids"], ["c_1", "r_1", "rc_1"])

    def test_chat_id_continues_any_chat(self):
        self.chat("more", chat_id="c_abc")
        self.assertEqual(self.g.sent[0]["ids"], ["c_abc", "r_x", "rc_x"])

    def test_continues_across_formats_and_streaming(self):
        self.g.script = [["on", "one"]]
        self.chat("a", stream=True)
        self.chat(self.history("a", "one", "b"))
        self.assertTrue(self.g.sent[1]["ids"])

    def test_no_message_text_is_saved(self):
        self.g.script = ["private answer"]
        self.chat("private question")
        self.assertNotIn("private", (self.folder / "chats.json").read_text())


class Tasks(Case):
    def test_task_mode_is_sent(self):
        self.chat(model="gemini-task-neon-high")
        self.assertEqual((self.g.sent[0]["task"], self.g.sent[0]["model"]), (True, "gemini-4-neon-high"))

    def test_never_repeated_when_it_may_have_acted(self):
        for failure in (GeminiError("x"), TimeoutError(), ConnectionResetError()):
            self.start()
            self.g.script = [failure, "again"]
            self.assertEqual(self.chat(model="gemini-task")[0], 502)
            self.assertEqual(len(self.g.sent), 1)

    def test_repeated_when_refused(self):
        self.g.script = [Refused("no"), "done"]
        self.assertEqual(self.chat(model="gemini-task")[0], 200)

    def test_tasks_and_chats_do_not_mix(self):
        self.g.script = ["one"]
        self.chat("a", model="gemini-task")
        history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "one"},
                   {"role": "user", "content": "b"}]
        self.chat(history)
        self.assertIsNone(self.g.sent[1]["ids"])
        self.assertEqual(self.chat("b", chat_id="c_1")[0], 400)
        self.assertEqual(self.chat("b", model="gemini-task", chat_id="c_1")[0], 200)


class Formats(Case):
    def test_openai_stream(self):
        self.g.script = [["Hel", "Hello", "Hello you"]]
        events = self.chat(stream=True)[1]
        text = "".join(e["choices"][0]["delta"].get("content") or "" for e in events)
        self.assertEqual((text, events[-1]["choices"][0]["finish_reason"]), ("Hello you", "stop"))
        self.assertEqual(events[-1]["served_by"], "GEMINI-4-NEON")

    def test_openai_tools_round_trip(self):
        self.g.script = [CALL, "Sunny"]
        r = self.chat("weather?", tools=TOOLS)[1]["choices"][0]
        self.assertEqual(r["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(r["message"]["tool_calls"][0]["function"]["arguments"]), {"city": "Goa"})
        self.chat([{"role": "user", "content": "weather?"}, r["message"], {
            "role": "tool", "tool_call_id": r["message"]["tool_calls"][0]["id"], "content": "30C"}], tools=TOOLS)
        self.assertTrue(self.g.sent[1]["ids"])
        self.assertTrue(self.g.sent[1]["prompt"].startswith("[Tool result for weather]:\n30C"))

    def test_openai_tools_stream(self):
        self.g.script = [CALL]
        events = self.chat("w", tools=TOOLS, stream=True)[1]
        calls = [e["choices"][0]["delta"]["tool_calls"] for e in events if "tool_calls" in e["choices"][0]["delta"]]
        self.assertEqual(calls[0][0]["function"]["name"], "weather")

    def test_json_that_is_not_a_known_tool_stays_text(self):
        self.g.script = ['```json\n{"name": "Ada"}\n```']
        r = self.chat("w", tools=TOOLS)[1]["choices"][0]
        self.assertIn("Ada", r["message"]["content"])
        self.assertNotIn("tool_calls", r["message"])

    def test_images(self):
        self.chat([{"role": "user", "content": [
            {"type": "text", "text": "what?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}}]}])
        self.assertEqual(self.g.sent[0]["files"], [("/ref", "image/png")])

    def test_anthropic(self):
        self.g.script = ["Hello"]
        r = self.claude(system="Be brief")[1]
        self.assertEqual((r["content"], r["stop_reason"]), ([{"type": "text", "text": "Hello"}], "end_turn"))
        self.assertIn("Be brief", self.g.sent[0]["prompt"])
        r = self.claude([{"role": "user", "content": "hi"}, {"role": "assistant", "content": r["content"]},
                         {"role": "user", "content": "more"}], system="Be brief")[1]
        self.assertEqual(self.g.sent[1]["prompt"], "more")

    def test_anthropic_stream(self):
        self.g.script = [["Hel", "Hello"]]
        events = self.claude(stream=True)[1]
        self.assertEqual([e["type"] for e in events], [
            "message_start", "content_block_start", "content_block_delta", "content_block_delta",
            "content_block_stop", "message_delta", "message_stop"])

    def test_anthropic_tools_round_trip(self):
        tools = [{"name": "weather", "input_schema": {"type": "object"}}]
        for stream in (False, True):
            self.g.script = [CALL]
            r = self.claude("weather?", tools=tools, stream=stream)[1]
            if stream:
                self.assertEqual([e["type"] for e in r], [
                    "message_start", "content_block_start", "content_block_delta", "content_block_stop",
                    "message_delta", "message_stop"])
                self.assertEqual(json.loads(r[2]["delta"]["partial_json"]), {"city": "Goa"})
        self.g.script = [CALL]
        r = self.claude("weather now?", tools=tools)[1]
        self.assertEqual((r["stop_reason"], r["content"][0]["input"]), ("tool_use", {"city": "Goa"}))
        self.claude([{"role": "user", "content": "weather now?"}, {"role": "assistant", "content": r["content"]},
                     {"role": "user", "content": [{"type": "tool_result", "tool_use_id": r["content"][0]["id"],
                                                   "content": "30C"}]}], tools=tools)
        self.assertTrue(self.g.sent[-1]["ids"])
        self.assertIn("[Tool result for weather]:\n30C", self.g.sent[-1]["prompt"])

    def test_cleaning(self):
        tool = "```python?code_reference&code_event_index=1\nprint(1)\n```\n\n391"
        code = "Here:\n```python\nprint(1)\n```\nSee `x` at http://a.b/c ok"
        for text, want in ((tool, "391"), (code, code), ('Hi\n<FollowUp label="x" query="y"/>', "Hi"), ("1 < 2", "1 < 2")):
            sent = ""
            for i in range(len(text) + 1):
                part = clean(text[:i])
                if not sent.startswith(part):
                    self.assertTrue(part.startswith(sent), (sent, part))
                    sent = part
            self.assertEqual(clean(text, final=True), want)
            self.assertTrue(want.startswith(sent))


class Tracking(Case):
    def test_answers_are_recorded(self):
        self.g.script = [ModelUnavailable("x"), "first", GeminiError("bad"), GeminiError("bad"), GeminiError("bad")]
        answer = self.chat()[1]
        self.chat()
        listed = self.call("/v1/outputs")[1]
        self.assertEqual([r["error"] for r in listed["data"]], ["bad", None])
        self.assertNotIn("output", listed["data"][0])
        self.assertEqual(listed["models"]["GEMINI-4-HELIUM"]["fallbacks"], 1)
        self.assertEqual(self.call("/v1/outputs/" + answer["id"])[1]["output"], "first")
        self.assertEqual(self.call("/v1/outputs/none")[0], 404)

    def test_text_can_be_left_out(self):
        self.server.outputs.save_text = False
        self.g.script = ["secret"]
        self.chat()
        self.assertNotIn("secret", (self.folder / "outputs.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
