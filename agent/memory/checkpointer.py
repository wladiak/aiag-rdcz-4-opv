"""Short-term (working) memory: LangGraph thread checkpoints (CLAUDE.md §4).

The other half of §4. Where sqlite_store.py holds *facts that outlive the
conversation*, this holds *the conversation itself* - the graph state after
every node, keyed by a thread id.

>> WHY THIS IS NOT JUST "KEEP A LIST OF MESSAGES IN RAM".
>> Three things fall out of using the checkpointer that a list does not give
>> you, and all three matter here:
>>
>>   1. Continuity across restarts. Quit the CLI, start it again with the same
>>      thread id, and the plan-in-progress is still there. A list dies with
>>      the process.
>>   2. State, not just messages. The plan, the completed steps and the routing
>>      decision are all in the graph state (agent/graph/state.py), and the
>>      checkpointer persists all of it atomically at each superstep. Rebuilding
>>      that from a message list means re-deriving it, i.e. guessing.
>>   3. Time travel and inspection. `saver.list(config)` walks every superstep
>>      of a past run, which is how you debug a supervisor that routed wrongly
>>      three turns ago.
>>
>> WHY A SEPARATE FILE FROM memory.db. Different lifecycle. Checkpoints are
>> per-thread scratch you can delete wholesale to reset a stuck conversation;
>> memories are the thing you would be upset to lose. Keeping them in one file
>> makes "clear the working state" a scary operation instead of `rm`.
"""

from __future__ import annotations

from pathlib import Path

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

DEFAULT_CHECKPOINT_FILENAME = "checkpoints.db"


async def build_checkpointer(path: Path | str) -> AsyncSqliteSaver:
    """Open (creating if needed) the checkpoint database.

    >> THE *ASYNC* SAVER, AND THIS IS NOT INTERCHANGEABLE WITH THE SYNC ONE.
    >> Every node in this graph is `async def`, so the graph is driven with
    >> `ainvoke`, and LangGraph then calls the checkpointer's `aput`/`aget`.
    >> The plain `SqliteSaver` implements only the sync half and raises
    >>
    >>     NotImplementedError: The SqliteSaver does not support async methods
    >>
    >> on the very first turn. It is a clear error, but it arrives at RUNTIME
    >> rather than at wiring time, which is worth knowing about in advance if
    >> you are following LangGraph tutorials - most of them are synchronous and
    >> reach for SqliteSaver.
    >>
    >> This one is returned rather than used as a context manager because the
    >> agent owns it for its whole lifetime; `Agent.close()` closes it.
    """
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    connection = await aiosqlite.connect(checkpoint_path)
    # WAL lets another process read the checkpoints (to inspect a past run)
    # while this one is writing, instead of erroring with "database is locked".
    await connection.execute("PRAGMA journal_mode=WAL;")

    saver = AsyncSqliteSaver(connection)
    await saver.setup()  # creates the checkpoint tables on first use
    return saver
