"""Chat memory: the LangGraph checkpointer that remembers each conversation (thread_id).

SQLite-backed saver that stores to the file named by CHECKPOINT_DB so that
conversation history survives a restart of the API container.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

CHECKPOINT_DB = os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")


@asynccontextmanager
async def open_checkpointer():
    Path(CHECKPOINT_DB).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(CHECKPOINT_DB) as saver:
        yield saver
