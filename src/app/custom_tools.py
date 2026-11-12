"""Tasks 7 and 8: four tools. Names, arguments, outputs, errors, metric and log names are FIXED (the autograder checks them).

The heavy parts are PROVIDED (kb/store.py: stats / outline / delete_document, kb/pipeline.py: ingest_file).
You write the tool wrappers: signature + docstring (the docstring is the prompt: say WHEN to use it, describe each argument),
validation, ToolException with `ERROR[CODE]: what happened. Next step: what to do.`, the metric, the log line, `handle_tool_error = True`.
All four are `async def` (blocking calls go through asyncio.to_thread). They act on the CALLING USER's knowledge base:
`runtime.context.user_id` (task 6), never on another user's. build_custom_tools(kb) returns all four.
Look at kb/tools.py for the pattern (ToolRuntime, ToolException, handle_tool_error).
"""
import asyncio
import time

from langchain.tools import ToolRuntime
from langchain_core.tools import ToolException, tool
from opentelemetry import metrics

from app.context import Ctx
from app.errors import to_tool_exception
from app.kb import files
from app.kb.pipeline import ingest_file
from app.kb.store import KnowledgeBase
from app.telemetry import log

_meter = metrics.get_meter("agent")
_KBSTATS_CALLS = _meter.create_counter("kbstats.calls", unit="1", description="kb_stats tool calls")
_OUTLINE_CALLS = _meter.create_counter("outline.calls", unit="1", description="document_outline tool calls")
_DELETE_CALLS = _meter.create_counter("delete.calls", unit="1", description="delete_document tool calls")
_UPDATE_CALLS = _meter.create_counter("update.calls", unit="1", description="update_document tool calls")


def build_custom_tools(kb: KnowledgeBase) -> list:

    @tool
    async def kb_stats(runtime: ToolRuntime[Ctx], top_keywords: int = 5) -> str:
        """Return statistics about the current user's knowledge base: number of documents, sections,
        chunks, and the most common keywords. Use this when the user asks how many documents are in
        their knowledge base, what topics it covers, or for a quick overview of its contents.

        Args:
            top_keywords: how many top keywords to show (1-20, default 5)
        """
        t0 = time.perf_counter()
        user_id = runtime.context.user_id or runtime.context.session_id
        if not (1 <= top_keywords <= 20):
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _KBSTATS_CALLS.add(1, {"status": "error"})
            log.info("kb_stats_done", tool="kb_stats", status="error", duration_ms=duration_ms)
            raise ToolException(
                f"ERROR[INVALID_INPUT]: top_keywords must be between 1 and 20 (got {top_keywords}). "
                "Next step: retry with a value in the range 1-20."
            )
        s = await asyncio.to_thread(kb.stats, user_id)
        duration_ms = round((time.perf_counter() - t0) * 1000)
        _KBSTATS_CALLS.add(1, {"status": "ok"})
        log.info("kb_stats_done", tool="kb_stats", status="ok", duration_ms=duration_ms)
        if s["documents"] == 0:
            return "The knowledge base is empty."
        kws = ", ".join(s["keywords"][:top_keywords])
        return f"{s['documents']} documents, {s['sections']} sections, {s['chunks']} chunks. Top keywords: {kws}."

    @tool
    async def document_outline(doc_name: str, runtime: ToolRuntime[Ctx]) -> str:
        """Return the structure of one document in the user's knowledge base: its sections in
        reading order, with heading levels, page numbers and summaries. Use this when the user asks
        what a document contains, how it is organised, or which section covers a topic (then search
        that section with search_knowledge_base).

        Args:
            doc_name: the file name of the document (from the KNOWLEDGE BASE list)
        """
        t0 = time.perf_counter()
        user_id = runtime.context.user_id or runtime.context.session_id

        # Resolve name (case-insensitive, partial match)
        exact = await asyncio.to_thread(kb.resolve_doc_name, user_id, doc_name)
        if exact is None:
            docs = await asyncio.to_thread(kb.documents, user_id)
            names = ", ".join(f'"{d["filename"]}"' for d in docs) or "(none)"
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _OUTLINE_CALLS.add(1, {"status": "error"})
            log.info("document_outline_done", tool="document_outline", status="error",
                     duration_ms=duration_ms, sections=0)
            raise ToolException(
                f"ERROR[UNKNOWN_DOCUMENT]: No document matches '{doc_name}'. "
                f"Documents in this knowledge base: {names}. "
                "Next step: retry with one of the listed names."
            )

        # Find doc_id for the resolved name
        docs = await asyncio.to_thread(kb.documents, user_id)
        doc = next((d for d in docs if d["filename"] == exact), None)
        if doc is None:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _OUTLINE_CALLS.add(1, {"status": "error"})
            log.info("document_outline_done", tool="document_outline", status="error",
                     duration_ms=duration_ms, sections=0)
            raise ToolException(
                f"ERROR[UNKNOWN_DOCUMENT]: Document '{exact}' not found in this knowledge base. "
                "Next step: use a name from the KNOWLEDGE BASE list."
            )

        sections = await asyncio.to_thread(kb.outline, user_id, doc["doc_id"])
        n = len(sections)
        lines = [f"Outline of '{exact}' ({n} sections):"]
        for i, s in enumerate(sections, start=1):
            page_start, page_end = s.get("page_start"), s.get("page_end")
            if page_start is not None:
                page = f" (p.{page_start}-{page_end})" if page_start != page_end else f" (p.{page_start})"
            else:
                page = ""
            lines.append(f"{i}. [L{s['level']}] {s['heading']}{page}: {s['summary']}")

        duration_ms = round((time.perf_counter() - t0) * 1000)
        _OUTLINE_CALLS.add(1, {"status": "ok"})
        log.info("document_outline_done", tool="document_outline", status="ok",
                 duration_ms=duration_ms, sections=n)
        return "\n".join(lines)

    @tool
    async def delete_document(doc_name: str, runtime: ToolRuntime[Ctx]) -> str:
        """Remove a document from the user's knowledge base. Use this when the user explicitly asks
        to delete or remove a document. The document and all its searchable content will be
        permanently removed.

        Args:
            doc_name: the file name of the document to delete (from the KNOWLEDGE BASE list)
        """
        t0 = time.perf_counter()
        user_id = runtime.context.user_id or runtime.context.session_id
        exact = await asyncio.to_thread(kb.resolve_doc_name, user_id, doc_name)
        if exact is None:
            docs = await asyncio.to_thread(kb.documents, user_id)
            names = ", ".join(f'"{d["filename"]}"' for d in docs) or "(none)"
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _DELETE_CALLS.add(1, {"status": "error"})
            log.info("delete_document_done", tool="delete_document", status="error",
                     duration_ms=duration_ms)
            raise ToolException(
                f"ERROR[UNKNOWN_DOCUMENT]: No document matches '{doc_name}'. "
                f"Documents in this knowledge base: {names}. "
                "Next step: retry with one of the listed names."
            )
        docs = await asyncio.to_thread(kb.documents, user_id)
        doc = next((d for d in docs if d["filename"] == exact), None)
        if doc is None:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _DELETE_CALLS.add(1, {"status": "error"})
            log.info("delete_document_done", tool="delete_document", status="error",
                     duration_ms=duration_ms)
            raise ToolException(
                f"ERROR[UNKNOWN_DOCUMENT]: Document '{exact}' not found. "
                "Next step: use a name from the KNOWLEDGE BASE list."
            )
        await asyncio.to_thread(kb.delete_document, user_id, doc["doc_id"])
        remaining = await asyncio.to_thread(kb.documents, user_id)
        duration_ms = round((time.perf_counter() - t0) * 1000)
        _DELETE_CALLS.add(1, {"status": "ok"})
        log.info("delete_document_done", tool="delete_document", status="ok",
                 duration_ms=duration_ms, remaining=len(remaining))
        return f"Deleted '{exact}'. {len(remaining)} documents left."

    @tool
    async def update_document(doc_name: str, source: str, runtime: ToolRuntime[Ctx]) -> str:
        """Replace a document in the knowledge base with a new version the user uploaded.
        The document keeps its original file name. Use this when the user uploads a revised version
        of an existing document.

        Args:
            doc_name: the file name of the document to replace (from the KNOWLEDGE BASE list)
            source: the file_id of the newly uploaded replacement file
        """
        t0 = time.perf_counter()
        user_id = runtime.context.user_id or runtime.context.session_id
        session_id = runtime.context.session_id
        exact = await asyncio.to_thread(kb.resolve_doc_name, user_id, doc_name)
        if exact is None:
            docs = await asyncio.to_thread(kb.documents, user_id)
            names = ", ".join(f'"{d["filename"]}"' for d in docs) or "(none)"
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _UPDATE_CALLS.add(1, {"status": "error"})
            log.info("update_document_done", tool="update_document", status="error",
                     duration_ms=duration_ms)
            raise ToolException(
                f"ERROR[UNKNOWN_DOCUMENT]: No document matches '{doc_name}'. "
                f"Documents in this knowledge base: {names}. "
                "Next step: retry with one of the listed names."
            )
        # Find old doc_id before ingesting
        docs = await asyncio.to_thread(kb.documents, user_id)
        old_doc = next((d for d in docs if d["filename"] == exact), None)
        if old_doc is None:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _UPDATE_CALLS.add(1, {"status": "error"})
            log.info("update_document_done", tool="update_document", status="error",
                     duration_ms=duration_ms)
            raise ToolException(
                f"ERROR[UNKNOWN_DOCUMENT]: Document '{exact}' not found. "
                "Next step: use a name from the KNOWLEDGE BASE list."
            )
        # Resolve upload path
        try:
            path, _ = files.resolve(session_id, source.strip())
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _UPDATE_CALLS.add(1, {"status": "error"})
            log.info("update_document_done", tool="update_document", status="error",
                     duration_ms=duration_ms)
            raise to_tool_exception(exc) from exc
        # Ingest the new version under the OLD file name
        try:
            result, existing = await ingest_file(kb, user_id, path, exact, runtime.config)
        except Exception as exc:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _UPDATE_CALLS.add(1, {"status": "error"})
            log.info("update_document_done", tool="update_document", status="error",
                     duration_ms=duration_ms)
            raise to_tool_exception(exc) from exc
        if existing:
            duration_ms = round((time.perf_counter() - t0) * 1000)
            _UPDATE_CALLS.add(1, {"status": "ok"})
            log.info("update_document_done", tool="update_document", status="ok",
                     duration_ms=duration_ms, changed=False)
            return f"'{exact}' is already up to date."
        # Only after successful ingest, delete the old version
        await asyncio.to_thread(kb.delete_document, user_id, old_doc["doc_id"])
        duration_ms = round((time.perf_counter() - t0) * 1000)
        _UPDATE_CALLS.add(1, {"status": "ok"})
        log.info("update_document_done", tool="update_document", status="ok",
                 duration_ms=duration_ms, changed=True,
                 sections=len(result.sections), chunks=result.n_chunks)
        return f"Updated '{exact}': {len(result.sections)} sections, {result.n_chunks} chunks."

    for t in (kb_stats, document_outline, delete_document, update_document):
        t.handle_tool_error = True
    return [kb_stats, document_outline, delete_document, update_document]
