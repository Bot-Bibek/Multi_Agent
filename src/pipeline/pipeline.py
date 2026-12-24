import time
from datetime import datetime
from pathlib import Path

import pypandoc
from langchain_core.messages import HumanMessage

from src.agents.agent import (
    build_reader_agent,
    build_search_agent,
    critic_chain,
    writer_chain,
)

WAIT_SECONDS = 60  # lets the per-minute token limit reset
MAX_ATTEMPTS = 3
SEARCH_LIMIT = 3000  
SCRAPE_LIMIT = 4000
OUTPUT_DIR = Path("outputs")


def header(text: str) -> None:
    print("\n" + "=" * 50)
    print(text)
    print("=" * 50)


def run_step(name: str, action) -> str:
    """Run one step, retrying if it fails or returns nothing."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            text = action()
            if not text or not text.strip():
                raise RuntimeError("empty result")
            print(text)
            return text
        except Exception as error:
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError(f"{name} failed: {error}") from error
            print(f"{name} failed ({error}). Retrying in {WAIT_SECONDS}s...")
            time.sleep(WAIT_SECONDS)


def ask_agent(agent, prompt: str) -> str:
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    content = result["messages"][-1].content
    if isinstance(content, str):
        return content
    # Some models return a list of content blocks instead of a string
    return "".join(
        block if isinstance(block, str) else block.get("text", "") for block in content
    )


def save_markdown(text: str, path: Path) -> None:
    path.write_text(text, encoding="utf-8")
    print(f"\nSaved: {path}")


def save_word(markdown: str, path: Path) -> None:
    pypandoc.convert_text(markdown, "docx", format="gfm", outputfile=str(path))
    print(f"\nSaved: {path}")


def run_research_pipeline(topic: str) -> dict:
    state = {}
    # A new folder per run, so earlier reports are not overwritten
    run_dir = OUTPUT_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    header("Step 1 - Search agent is working")
    state["search_results"] = run_step(
        "Search",
        lambda: ask_agent(
            build_search_agent(),
            f"Find recent, reliable and detailed information about: {topic}",
        ),
    )
    search_summary = state["search_results"][:SEARCH_LIMIT]
    time.sleep(WAIT_SECONDS)

    header("Step 2 - Reader agent is scraping top resources")
    state["scraped_content"] = run_step(
        "Reader",
        lambda: ask_agent(
            build_reader_agent(),
            f"Based on these search results about '{topic}', pick the 2 most "
            f"relevant URLs and scrape them. If a page fails, try another.\n\n"
            f"Search Results:\n{search_summary}",
        ),
    )
    time.sleep(WAIT_SECONDS)

    # Built once, so the writer and critic see exactly the same text
    research = (
        "SEARCH SUMMARIES (not verified by scraping):\n"
        f"{search_summary}\n\n"
        f"SCRAPED CONTENT:\n{state['scraped_content'][:SCRAPE_LIMIT]}"
    )

    header("Step 3 - Writer is drafting the report")
    state["report"] = run_step(
        "Writer",
        lambda: writer_chain.invoke({"topic": topic, "research": research}),
    )
    # Markdown copy first, so the report survives if the Word export fails
    save_markdown(state["report"], run_dir / "report.md")
    save_word(state["report"], run_dir / "report.docx")
    time.sleep(WAIT_SECONDS)

    header("Step 4 - Critic is reviewing the report")
    state["feedback"] = run_step(
        "Critic",
        lambda: critic_chain.invoke(
            {"topic": topic, "research": research, "report": state["report"]}
        ),
    )
    save_markdown(state["feedback"], run_dir / "feedback.md")

    return state

