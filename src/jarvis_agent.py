import os
from pathlib import Path
from typing import List, Tuple
from datetime import datetime, UTC
import requests

from langchain_aws import ChatBedrock
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_community.utilities import SerpAPIWrapper


SYSTEM_PROMPT = """You are a helpful research assistant named Jarvis.
You are methodical and always think step-by-step.

Current date (UTC): {current_date}

Goal:
- Answer the user's query accurately, preferring recent, trustworthy sources.
- First, use web search to gather relevant, up-to-date information.
- Then, synthesize the information into a clear, concise summary in markdown.
- Write the summary to a file named 'summary.txt'.
- Finally, confirm that the file has been written and state its location.

When thinking, you can reason step by step, but the final answer should be a clean summary plus a short confirmation about the file.
"""


def web_search(query: str, num_results: int = 5) -> List[dict]:
    """Simple SerpAPI search using LangChain wrapper."""
    if "SERPAPI_API_KEY" not in os.environ:
        raise RuntimeError("SERPAPI_API_KEY is not set.")
    serp = SerpAPIWrapper()

    # For current langchain_community, use .results(query) without extra kwargs
    results = serp.results(query)

    # Try to trim to num_results manually
    if isinstance(results, dict) and "organic_results" in results:
        organic = results["organic_results"] or []
        return organic[:num_results]
    elif isinstance(results, list):
        return results[:num_results]
    return []


def write_summary_file(content: str, filename: str = "summary.txt") -> Path:
    """Write summary to summary.txt and return its path."""
    path = Path(filename).resolve()
    path.write_text(content, encoding="utf-8")
    return path


def build_llm() -> ChatBedrock:
    """Build a Nova Pro chat model via Bedrock."""
    return ChatBedrock(
        model_id="amazon.nova-pro-v1:0",
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
        temperature=0.2,
    )


def fetch_url(url: str, timeout: int = 10) -> str:
    """Fetch raw text content from a URL with basic safety."""
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
    except Exception as e:
        return f"Error fetching URL {url}: {e}"

    # Very simple heuristic: return text, but truncate if huge
    text = resp.text
    max_chars = 4000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[Truncated]"
    return text


def run_jarvis(query: str) -> Tuple[str, str, str]:
    """
    End-to-end flow (no Strands):

    1) Web search via SerpAPI
    2) Optionally fetch top result page
    3) Ask Nova Pro to synthesize into a markdown summary
    4) Write summary.txt
    5) Return (answer_to_user, summary_file_path, raw_summary)
    """
    current_date = datetime.now(UTC).strftime("%Y-%m-%d")

    # 1) Web search
    search_results = web_search(query, num_results=5)

    # Build a compact text block the LLM can consume
    snippets = []
    for i, r in enumerate(search_results, start=1):
        title = r.get("title") or ""
        snippet = r.get("snippet") or ""
        link = r.get("link") or r.get("url", "")
        snippets.append(f"{i}. {title}\n   {snippet}\n   Source: {link}")
    search_context = "\n\n".join(snippets) if snippets else "No search results found."

    # 2) Optionally, fetch the top URL for deeper context
    page_context = ""
    if search_results:
        top_link = search_results[0].get("link") or search_results[0].get("url")
        if top_link:
            page_text = fetch_url(top_link)
            page_context = (
                f"\n\nFetched page content from top result ({top_link}):\n\n{page_text}"
            )

    # 3) Ask Nova Pro to write the summary
    llm = build_llm()
    system_text = SYSTEM_PROMPT.format(current_date=current_date)
    messages = [
        SystemMessage(content=system_text),
        HumanMessage(
            content=(
                f"User question: {query}\n\n"
                f"Here are web search results:\n\n{search_context}\n"
                f"{page_context}\n\n"
                "Please:\n"
                "1. Synthesize the key points into a clear markdown summary.\n"
                "2. At the end, add a short note confirming that this will be written "
                "to 'summary.txt'."
            )
        ),
    ]

    llm_response = llm.invoke(messages)
    summary_markdown = llm_response.content

    # 4) Write summary.txt
    summary_path = write_summary_file(summary_markdown)

    # 5) Build final user-facing message
    final_answer = (
        f"Here is your summary for: {query}\n\n"
        f"{summary_markdown}\n\n"
        f"The summary has been written to: {summary_path}"
    )

    return final_answer, str(summary_path), summary_markdown


if __name__ == "__main__":
    user_q = input("Enter your research question: ").strip()
    if not user_q:
        user_q = "What were the key announcements from AWS re:Invent 2025?"

    final, path, _ = run_jarvis(user_q)

    print("\n--- FINAL AGENT RESPONSE ---")
    print(final)
    print("---------------------------")

    if Path(path).exists():
        print("\n--- VERIFICATION: summary.txt ---")
        print(Path(path).read_text(encoding="utf-8"))
        print("---------------------------------")
