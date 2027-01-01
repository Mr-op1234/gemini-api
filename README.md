# gemini-api

Use Gemini from any app that speaks the OpenAI or Anthropic API, through your own gemini.google.com login.
It needs Python 3.10 or newer and nothing else.

It uses Gemini's private web interface, not Google's official API. Google can change it at any time and
may restrict accounts that use it this way.

## Start

1. Sign in at [gemini.google.com](https://gemini.google.com). A separate browser profile with only that
   account is best.
2. Export that site's cookies in **Netscape format** with a cookie export extension you trust. Save the
   file as `cookies.txt` in this folder.
3. If the browser was signed in to several Google accounts, put the email to use in `account.txt`.
4. Run it:

   ```
   python gemini_api.py
   ```

It prints the addresses and the account in use. Your API key is made on the first start, in `api_key.txt`.

Without `cookies.txt` it still answers, but only with the model Gemini gives signed-out visitors.

## Connect an app

| | OpenAI apps | Anthropic apps |
|---|---|---|
| Base URL | `http://localhost:8090/v1` | `http://localhost:8090` |
| API key | from `api_key.txt` | from `api_key.txt` |

Streaming, tool calling and images (as base64) work in both. Set a long timeout, 3 minutes or more:
Gemini can take over a minute to answer.

## Models

| Model | |
|---|---|
| `gemini-4-helium`, `-medium`, `-high` | Everyday model, with more thinking |
| `gemini-4-neon`, `-medium`, `-high` | Deeper model, with more thinking |
| `gemini-auto` | Gemini chooses |
| `gemini-anonymous` | Never uses your account |
| `gemini-task`, `gemini-task-helium`, `gemini-task-neon-high`, ... | Task mode, see below |

**If a model is unavailable** or its limit is reached, another one answers: Neon and Helium stand in for
each other, then `gemini-auto`. Unknown names use `gemini-4-helium`. Every reply says what happened:

| Field | |
|---|---|
| `model` | the model used |
| `served_by` | the name Gemini itself reported |
| `fallback_from` | the model you asked for, if another one answered |
| `chat_id` | the Gemini chat holding the answer |
| `continued` | whether an existing chat was continued |
| `attempts` | how many times it was sent |

When streaming, these are on the last chunk (OpenAI) or on `message_delta` (Anthropic).

**If a request fails**, it is sent up to 3 times. It is not repeated once part of a streamed answer has
reached you.

## Task mode

Task models can act in the apps connected to your Gemini account, such as sending or changing things,
instead of only answering. Use them on purpose:

- they work only on the computer running the server;
- a task that may already have acted is never sent again;
- a task and a normal chat never continue each other.

## Chats

Apps resend the whole conversation with each message. When it matches an earlier chat, only the new
message is sent and the same Gemini chat continues. To continue any other chat, add `"chat_id": "c_..."`
to the request.

| | |
|---|---|
| `GET /v1/chats` | list the newest 100 |
| `GET /v1/chats/{id}` | read the last 20 exchanges |
| `PATCH /v1/chats/{id}` with `{"title": "New name"}` | rename |
| `DELETE /v1/chats/{id}` | delete for good |

Rename and delete work only when the server was started with `--allow-writes`. `"applied": true` means
the change was checked afterwards.

## Answer history

Each answer is recorded in `outputs.jsonl` with its model, time taken, tries and error.

| | |
|---|---|
| `GET /v1/outputs` | the last 100, and totals per model |
| `GET /v1/outputs/{id}` | one answer with its text; `{id}` is the reply's `id` |

`--no-save-outputs` keeps the record without the text. Questions are never recorded.

## Sharing

**Give someone the program:** share the GitHub repository, or copy only the files git tracks. Each
person adds their own `cookies.txt`. **Never share** `cookies.txt` (it opens your Google account),
`account.txt`, `api_key.txt`, `chats.json` or `outputs.jsonl`. Git already ignores them.

**Let other devices use yours:** start it with `--host 0.0.0.0` and give them the key. Anyone with the
key uses your account and can read your chats and answer history. Traffic is not encrypted, so do this
only on a network you trust.

## Problems

- **The login has expired:** export `cookies.txt` again. No restart is needed.
- **The port is in use:** add `--port 8091`.

For LLMs and coding agents: [AGENTS.md](AGENTS.md)

Tests, which need no login: `python -m unittest`

Parts are based on [gemini-web2api](https://github.com/Sophomoresty/gemini-web2api) (MIT).
