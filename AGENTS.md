# Guide for LLMs and coding agents

gemini-api is a local server that gives Gemini an OpenAI and Anthropic compatible API by sending the same
requests as the gemini.google.com web app, with the user's own login. Python standard library only.
[README.md](README.md) is the full reference for people; this file is what an agent needs to use it
correctly or change it safely.

## Using it

**Start** (from this folder; leave it running):

```
python gemini_api.py                  # add --allow-writes to rename or delete chats
```

`GET http://localhost:8090/` answers `{"status": "ok"}` without a key when it is up. Everything else needs
the key from `api_key.txt`, as `Authorization: Bearer <key>` or `x-api-key: <key>`. Read the key from the
file in code; do not print it.

**Ask something:**

```python
import json, pathlib, urllib.request

key = pathlib.Path("api_key.txt").read_text().strip()
body = {"model": "gemini-4-neon", "messages": [{"role": "user", "content": "Hello"}]}
req = urllib.request.Request("http://localhost:8090/v1/chat/completions", json.dumps(body).encode(),
                             {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
reply = json.load(urllib.request.urlopen(req, timeout=400))
print(reply["choices"][0]["message"]["content"], reply["served_by"], reply["chat_id"])
```

The official SDKs work too: `OpenAI(base_url="http://localhost:8090/v1", api_key=key)` and
`Anthropic(base_url="http://localhost:8090", api_key=key)`.

| Request | Does |
|---|---|
| `POST /v1/chat/completions` | OpenAI format |
| `POST /v1/messages`, `/v1/messages/count_tokens` | Anthropic format |
| `GET /v1/models` | model names |
| `GET /v1/chats`, `GET /v1/chats/{id}` | list chats, read one |
| `PATCH /v1/chats/{id}` `{"title": "..."}`, `DELETE /v1/chats/{id}` | rename, delete (`--allow-writes`) |
| `GET /v1/outputs`, `GET /v1/outputs/{reply id}` | history of answers, one with its text |

**Choosing a model:** `gemini-4-helium` for everyday work, `gemini-4-neon` for harder questions, either with
`-medium` or `-high` for more thinking. `gemini-anonymous` never uses the account.

**Rules:**

- Use a timeout of at least 3 minutes. An answer often takes 5 to 60 seconds, sometimes more. Do not send
  the request again because it is slow: the server already retries.
- To continue a conversation, resend all its messages as usual, or send only the new one with `"chat_id"`.
- Check `fallback_from`. When it is not null, another model answered than the one you asked for.
- `gemini-task...` models can act in the user's connected apps, for example send or change things. Use one
  only when the user asked for that action.
- Deleting a chat cannot be undone. Delete only what the user named, and check that `applied` is true.
- Every normal request adds a chat to the user's Gemini history. After testing, delete the chats you made,
  by the `chat_id` of each reply.
- Images must be base64 (`data:` URLs in the OpenAI format).

| Status | Means | Do |
|---|---|---|
| 400 | the request is wrong | read the message and fix it |
| 401 | wrong key, or the login is missing or expired | the message says which; only the user can export a new `cookies.txt` |
| 403 | rename and delete are off | ask the user before restarting with `--allow-writes` |
| 404 | no such chat or address | list the chats |
| 502 | Gemini failed after the retries | wait, then try again or use another model |

## Private files

`cookies.txt` opens the user's whole Google account. Never print, copy, upload or commit it, nor
`account.txt`, `api_key.txt`, `chats.json` or `outputs.jsonl`. `.gitignore` covers them; keep it that way.

## Changing it

| File | Holds |
|---|---|
| `gemini_client.py` | everything about Gemini's web protocol: login, model ids, sending, chats, uploads |
| `conversation.py` | prompts, tool calls, continuing chats, fallback and retries |
| `gemini_api.py` | the HTTP server, both API formats, the record of answers, command line |
| `test_gemini_api.py` | offline tests with a stand-in for Gemini |

Run `python -m unittest` after each change. It takes about a second, needs no login and sends nothing.

**Keep these true:**

- No dependencies outside the standard library.
- Nothing is silent: a fallback, retry or failure shows in the reply and in the record.
- A task that may have acted is never sent again. Only a `Refused` error or an HTTP 4xx proves it did not.
- An answer is not restarted once part of it was streamed to the client.
- Rename and delete are sent once and then read back.
- `chats.json` holds ids and hashes, never message text.

**When Gemini changes its site**, start in `gemini_client.py`. These come from the web app and may move:

| What | Where it comes from |
|---|---|
| page token, build, account email, upload id | `SNlM0e`, `cfb2h`, `oPEP7c`, `qKIAYe` in the page at `/app` |
| model ids for this account | request `otAQ7b`, field 15: the id is at 0 and the category at 17 |
| list, read, rename, delete a chat | requests `MaZiqc`, `hNvQHb`, `MUAZcd`, `GzXR5e` |
| choosing the model | header `x-goog-ext-525001261-jspb`; the payload alone is ignored |
| name of the model that answered | field 42 of the answer |
| task mode | payload field 49 set to 40 |
| error codes | 1037 usage limit, 1050 and 1052 model unavailable, 1097 chat gone |

To find a new request id, search the app's main script (the `gstatic.com/_/mss/` address in the page) for
names such as `BardFrontendService.DeleteConversation`. Read how the app fills a write in before sending
one, and try it only on a chat you created.
