import time
from pathlib import Path

from langchain_core.messages import HumanMessage

from src.agents.agent import (
    build_reader_agent,
    build_search_agent,
    critic_chain,
    writer_chain,
)

WAIT_SECONDS = 60  # lets the per-minute token limit reset


def header(text: str) -> None:
    print("\n" + "=" * 50)
    print(text)
    print("=" * 50)


def ask_agent(agent, prompt: str) -> str:
    result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
    return result["messages"][-1].content


def require(text: str, step: str) -> str:
    """Stop early if a step returns nothing."""
    if not text or not text.strip():
        raise RuntimeError(f"{step} returned an empty result")
    return text


def run_research_pipeline(topic: str) -> dict:
    state = {}

    header("Step 1 - Search agent is working")
    state["search_results"] = require(
        ask_agent(
            build_search_agent(),
            f"Find recent, reliable and detailed information about: {topic}",
        ),
        "Search",
    )
    print(state["search_results"])
    time.sleep(WAIT_SECONDS)

    header("Step 2 - Reader agent is scraping top resources")
    state["scraped_content"] = require(
        ask_agent(
            build_reader_agent(),
            f"Based on these search results about '{topic}', pick the 2 most "
            f"relevant URLs and scrape them. If a page fails, try another.\n\n"
            f"Search Results:\n{state['search_results'][:3000]}",
        ),
        "Reader",
    )
    print(state["scraped_content"])
    time.sleep(WAIT_SECONDS)

    # Built once, so the writer and critic see exactly the same text
    research = (
        "SEARCH SUMMARIES (not verified by scraping):\n"
        f"{state['search_results'][:3000]}\n\n"
        f"SCRAPED CONTENT:\n{state['scraped_content'][:4000]}"
    )

    header("Step 3 - Writer is drafting the report")
    state["report"] = require(
        writer_chain.invoke({"topic": topic, "research": research}),
        "Writer",
    )
    print(state["report"])
    Path("report.md").write_text(state["report"], encoding="utf-8")
    time.sleep(WAIT_SECONDS)

    header("Step 4 - Critic is reviewing the report")
    state["feedback"] = require(
        critic_chain.invoke(
            {"topic": topic, "research": research, "report": state["report"]}
        ),
        "Critic",
    )
    print(state["feedback"])
    Path("feedback.md").write_text(state["feedback"], encoding="utf-8")

    return state
