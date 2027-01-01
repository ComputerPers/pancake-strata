"""STRATA_SIDE_QUERY_ONESHOT=1 (off by default).

An agent client sends small requests beside its conversation: the summary of a fetched page, a title.  On /v1/messages they have
no tools and one user message, and no later request continues them.  With the switch they go to the engine as
"strata_checkpoint": false: the engine keeps no checkpoint of them and does not park their state for a next turn, so they take no
place among the saved conversations.  The answer and the use of a cached prefix stay the same.

The first message of a plain chat without tools looks the same.  Its second turn then reads the first one again.  A client that
sends strata_checkpoint itself decides for itself.

The idea is ElXreno's (commit 4373596a in the ElXreno/Strata fork); the code is our own.
"""
from __future__ import annotations

ON = False                      # set once at start-up by configure()


def configure(env, applies: bool = True, say=print) -> bool:
    """`applies`: the server's engine reads ckpt=0 (the main engine)."""
    global ON
    value = (env.get("STRATA_SIDE_QUERY_ONESHOT") or "").strip()
    ON = value == "1"
    if ON:
        what = ("a /v1/messages request with no tools and one user message keeps no checkpoint (a chat without tools reads its "
                "first turn again)" if applies else "no effect here: this engine takes no strata_checkpoint")
        say(f"[strata] STRATA_SIDE_QUERY_ONESHOT={value}: on: {what}")
    return ON


def mark(req: dict) -> None:
    """Set strata_checkpoint false on a side query (in place).  The caller passes its own copy of the request."""
    if not ON or "strata_checkpoint" in req or req.get("tools") or req.get("strata_mcp"):
        return
    messages = req.get("messages")
    if isinstance(messages, list) and len(messages) == 1 and isinstance(messages[0], dict) and messages[0].get("role") == "user":
        req["strata_checkpoint"] = False
