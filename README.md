# GMN Bot Autonomy

An optional runtime for conversational routing, scoped social
memory and bounded proactive outreach. It exposes a structured decision to
the host. GMN Bot owns message delivery, permissions, native tools, and its
existing active-learning policies. See [the archive review](AUDIT.md).

## Development

Install Python 3.11 or newer, then run:

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m build
```

The host passes an async model caller, normalized events, and a private SQLite
path. Addressed conversations and eligible group interjections use the speech
policy automatically. Clear natural requests for recent earthquakes or bot
status resolve to known read-only host tools. Legacy `autonomy` commands remain
available. SQLite work runs in a thread. Model calls have deadlines and the host
bridge can fall back after failures. Encrypted review handoff uses cryptography. Keep the database and its owner-only
fingerprint key together in a private service directory. Never publish either.
Under systemd, ActiveLearningRuntime.open installs a SIGTERM checkpoint only if
the host has no existing handler. Other hosts can opt in with handle_sigterm=True
or call runtime.checkpoint_reviews() after stopping intake. A busy database may
skip the best-effort handoff. No model runs on shutdown. Only eligible pending
turns are restored once within 20 minutes. In-flight and confidential turns are excluded.

The host fallback handles normal messages and provider errors. Host action and
delivery run once, outside the fallback boundary. User input and model output
are treated as text. Feature development uses reviewed changes to the codebase.

See [the release script](scripts/publish.ps1) for a reproducible initial
publication and the manual-remote alternative.

## Social memory and outreach

Schema 3 adds scoped tables and retains prior memories, profiles and reviews.
After a quiet period the reviewer evaluates a bounded set of delivered turns.
Learning defaults on where permitted by the host. Ordinary phrases such as
`don't remember my messages` stop learning and clear the speaker's saved memories
and review evidence for that conversation type. In a private chat this also
revokes outreach and cancels pending delivery. Anonymous topics are unattributed.

- `private_only` context belongs to the same account and private peer. `secret`
  notes are reserved for direct recall in that private chat and omitted from
  prompt context and review. `group_only` entries stay in their source group.
- `public` stores anonymous topic identifiers from suitable group conversation
  or explicit sharing permission. It stores no attribution or original wording.
- Core facts have no expiry. Episodic entries expire after 7 to 28 days.

Outreach uses a bounded model evaluation followed by a durable SQLite reservation.
A confirmed message receipt consumes the budget. Failed or unacknowledged
attempts release the reservation and can be retried after five minutes.
Private outreach requires a natural invitation and supports follow-ups about
upcoming exams, interviews, presentations and performances. A one-time wellbeing
cue requires an invitation in the same message and contains no health details.
Established relationships can qualify for reconnection. Quiet groups can receive an opener
based on a recent neutral topic. Delivery has no time-of-day restriction and is
limited to two messages per account per day, spaced at least three hours apart
and at most one per destination per week, shortened to two days after a positive
private reply.
An unanswered private opener blocks another attempt.
The host's own notification, account and group policies still apply.
