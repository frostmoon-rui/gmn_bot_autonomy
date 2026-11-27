# GMN Bot Autonomy

An optional, standard-library runtime for bot-owned routing, explicitly saved
episodic memories and isolated model calls. It exposes a structured decision to
the host. GMN Bot owns message delivery, permissions, native tools, and its
existing active-learning policies. See [the archive review](AUDIT.md).

## Development

Install Python 3.11 or newer, then run:

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
```

The host passes an async model caller, normalized addressed events, and a
private SQLite path. Send `autonomy` for a command guide. Address the bot in any
group to use `autonomy chat: TEXT` or run a native tool such as
`autonomy run status`. Group dialogue uses the current question as context.
Private chat additionally supports `autonomy remember: TEXT`, `autonomy recall`,
and `autonomy forget`. The recall command lists recent entries directly from
SQLite and can run when the text model is unavailable. Memories are isolated by
bot account and speaker and expire after 30 days.
A heartbeat prunes expired entries. SQLite work runs in a thread. The model
caller has a deadline and a circuit breaker. There are no runtime dependencies.

The host fallback handles normal messages and provider errors. Host action and
delivery run once, outside the fallback boundary. User input and model output
are treated as text. Feature development uses reviewed changes to the codebase.

See [the release script](scripts/publish.ps1) for a reproducible initial
publication and the manual-remote alternative.

## Social conversation

The 0.2 runtime provides speech plans and a receipt-safe bubble formatter to the
host. Group decisions use a bounded room window, real-time phases and per-room
SQLite attention budgets. Private preference learning is opt-in and account scoped.
The background reviewer sees only a bounded set of delivered turns after a pause.
It persists structured evidence, communication preferences and eligible private
episodes with expiry and relevance scoring. Group context never receives private
profiles, notes or review evidence. Runtime errors fall back through the host bridge.

As of 0.2.1, explicit length feedback applies immediately and is persisted
after idle review even if the reviewer is unavailable. Group requests for
private chat records receive a fixed privacy response.
