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
private SQLite path. The runtime accepts `autonomy remember: TEXT`,
`autonomy chat: TEXT`, and `autonomy forget` privately. `autonomy run status`
is one of four parameterless native tools that the host can dispatch.
Memories are isolated by bot account and speaker, expire after 30 days,
and are included as quoted data only in explicitly routed private chats.
A heartbeat prunes expired entries. SQLite work runs in a thread. The model
caller has a deadline and a circuit breaker. There are no runtime dependencies.

The host fallback handles normal messages and provider errors. Host action and
delivery run once, outside the fallback boundary. User input and model output
are treated as text. Feature development uses reviewed changes to the codebase.

See [the release script](scripts/publish.ps1) for a reproducible initial
publication and the manual-remote alternative.
