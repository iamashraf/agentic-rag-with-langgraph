"""agentic-rag ask <company> | agentic-rag ingest"""

import argparse
import logging
import os
import signal
import sys
from functools import partial

from tavily import TavilyClient

from agentic_rag.config import ConfigError, load_settings
from agentic_rag.graph import build_graph
from agentic_rag.kb.ingest import ingest
from agentic_rag.kb.retrieve import search_kb
from agentic_rag.kb.store import open_store
from agentic_rag.llm import check_tool_calling, get_chat_model, get_embeddings
from agentic_rag.nodes.company import check_name
from agentic_rag.tools.web_search import WebSearch


def _stage(name: str, text: str) -> None:
    print(f"[{name}] {text}", file=sys.stderr, flush=True)


def run_ask(app, company: str) -> bool:
    """Print progress to stderr and the report, claim by claim, to stdout.
    False if the report model failed."""
    streamed, ok = False, True
    _stage("profile", "looking up the company")
    for mode, event in app.stream({"company_name": company}, stream_mode=["updates", "custom"]):
        if mode == "custom":
            streamed = True
            print(event, end="", flush=True)
            continue
        for node, update in event.items():
            if node == "profile":
                found = update["profile"]
                print(
                    f"[profile] real={found.is_real} sector={found.sector!r} "
                    f"competitors={found.competitors}",
                    file=sys.stderr,
                )
                if found.is_real:
                    _stage("research", f"researching {1 + len(found.competitors)} companies")
            elif node == "research":
                for name, result in update["research"].items():
                    origins = sorted({item.origin for item in result.evidence})
                    print(
                        f"[research] {name}: sources={origins} sufficient={result.sufficient} "
                        f"errors={result.errors}",
                        file=sys.stderr,
                    )
            elif node == "reject":
                print(update["final_report"])
            elif node == "report":
                ok = not update.get("report_errors")
    if streamed:
        print()
    return ok


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agentic-rag")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ask", help="write a competitor report").add_argument("company")
    commands.add_parser("ingest", help="load new or changed documents")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    try:
        if args.command == "ask":
            check_name(args.company)  # before the slow steps
        settings = load_settings()
        store = open_store(settings.chroma_dir, get_embeddings(settings))
        # `ask` syncs too, so an interrupted load completes; unchanged files cost nothing
        _stage("ingest", "loading documents")
        counts = ingest(settings.corpus_dir, store)
        if args.command == "ingest":
            print(counts)
            sys.exit(1 if counts["failed"] else 0)
        if counts["failed"]:
            logging.warning("%d document(s) could not be loaded", counts["failed"])
        key = settings.tavily_api_key.get_secret_value()
        web = WebSearch(lambda session: TavilyClient(api_key=key, session=session))
        # LangGraph joins its worker threads before KeyboardInterrupt surfaces, so end the
        # process instead. Set after ingest, which writes to the store.
        signal.signal(signal.SIGINT, lambda *_: os._exit(130))
        _stage("check", "checking the model")
        model = get_chat_model(settings)
        check_tool_calling(model)
        app = build_graph(
            model,
            partial(search_kb, store),
            web,
            settings.max_tool_calls,
            settings.max_parallel_research,
        )
        if not run_ask(app, args.company):
            sys.exit(1)
    except ConfigError as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as error:
        sys.exit(f"Failed: {type(error).__name__}: {error}")


if __name__ == "__main__":
    main()
