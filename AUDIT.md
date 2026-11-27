# Archive review

Both supplied archives were used as design references. The host archive's
runtime, storage, router, adapter and tests were reviewed against the running
host interfaces. This release implements the compatible subset and retains
the host's established learning, attention and proactive scheduling policies.

| Area | Finding and disposition |
| --- | --- |
| Namespaces and Phase 1/2 imports | Generic top-level imports could resolve to a host module. The host archive's scheduler references a Phase 1 module present only in the complete archive. The released runtime uses a single namespaced package and an explicit adapter. |
| OneBot adapter and action bus | The prototype calls a two-argument socket method and mutates a shared emitter per event. The host uses a one-argument JSON socket call with a receipt. Per-event routing and authorization remain in the host. |
| Registry and synthesized blocks | The prototype restores and executes generated Python in-process. An AST filter or subprocess with a timeout does not establish isolation. The release accepts structured decisions for a fixed allowlist and never imports model-generated code. |
| Storage and episodic memory | The design performs multiple synchronous SQLite writes in message handling and stores chat snippets based on inferred emotion. The release uses explicit private entries, a separately named database and threaded SQL work. |
| LLM router | Prototype model names are hardcoded, the default stub resembles success, and the claimed daily budget is not reset. Model selection uses the host and failures produce a fallback signal. |
| Pragmatics, proactivity, persona, circadian and cultural layers | Implicit mood or identity inference and artificial response delays were left out of the integration. Existing host rules retain their existing recipient and timing controls. |
| Meta-cognition, economics and multimodal layers | The supplied runtime includes fabricated reflection signals, a separate reciprocity ledger and rendering outside the host. Existing live host feedback remains authoritative. The independent runtime does not retain financial or inferred emotional profiles. |
| Background loops and tests | The original queues can grow without bound and an uncaught heartbeat error can end the worker. The new heartbeat is host supervised. Independent tests inject fake inputs and need no host checkout or QQ login. |
