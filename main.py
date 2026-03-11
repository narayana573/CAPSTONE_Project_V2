"""
Multi-Agent Automated Testing System
LangGraph orchestrator — Ollama (qwen2.5-coder) + EmbeddingGemma + Playwright JS
"""

import os
import json
import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Optional, TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from agents.agent_a_extractor import RequirementExtractor
from agents.agent_b_developer import PlaywrightDeveloper
from agents.agent_c_critic import QualityCritic
from utils.vector_store import VectorStoreManager
from utils.logger import setup_logger

load_dotenv()
logger = setup_logger(__name__)

MAX_ATTEMPTS = 5


# ── Shared state flowing through the graph ─────────────────────────────────
class AgentState(TypedDict, total=False):
    pdf_path: str
    scenarios: list[dict]
    generated_code: str          # combined JS output from Agent B
    generated_code_path: str     # path where generated code was saved
    fix_report: str
    known_issues: list[str]
    attempt: int
    status: str                  # "in_progress" | "approved" | "max_attempts_reached"


# ── Helpers ──────────────────────────────────────────────────────────────

def _sanitize_filename(name: str) -> str:
    """Sanitize a string to use as a filename."""
    sanitized = re.sub(r"[^0-9a-zA-Z_-]+", "_", name).strip("_-")
    return sanitized or "generated"


def _save_generated_code(code: str, state: AgentState) -> str:
    """Save generated code to playwright/generated_tests/scenarios/ and return the file path."""
    base_dir = Path("playwright") / "generated_tests"
    scenarios_dir = base_dir / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)

    requirement_name: Optional[str] = None
    if state.get("scenarios"):
        first = state["scenarios"][0]
        requirement_name = first.get("title") or first.get("id")

    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    if requirement_name:
        filename = f"test_{_sanitize_filename(requirement_name)}_{timestamp}.py"
    else:
        filename = f"test_{timestamp}.py"

    path = scenarios_dir / filename
    path.write_text(code, encoding="utf-8")
    logger.info(f"  Saved generated code → {path}")
    return str(path)


def _persist_approved_playwright_project(code: str, state: AgentState, output_dir: Path) -> None:
    """Persist the approved Playwright project and a copy of generated tests.

    * Saves an audit copy of the approved code.
    * Writes the full framework into the playwright/ folder.
    * Writes a copy in the output directory for easy review.
    """
    # Persist approved code for audit / history
    approved_path = _save_generated_code(code, state)
    logger.info(f"  Approved code persisted → {approved_path}")

    # Write the full Playwright framework into the project's playwright/ folder.
    _write_playwright_js_files(code, Path("playwright"))
    logger.info("  Playwright project generated under playwright/ (approved code)")

    # Also keep a copy of the output in the pipeline's output folder.
    tests_dir = output_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    _write_playwright_js_files(code, tests_dir)
    logger.info(f"  Playwright JS tests → {tests_dir}/")


# ── Graph builder ──────────────────────────────────────────────────────────
def build_graph(extractor: RequirementExtractor,
                developer: PlaywrightDeveloper,
                critic: QualityCritic) -> StateGraph:

    graph = StateGraph(AgentState)

    def node_extract(state: AgentState) -> AgentState:
        logger.info("═══ Agent A │ Requirement Extractor ═══")
        scenarios = extractor.extract(state["pdf_path"])
        logger.info(f"  ✔ Extracted {len(scenarios)} testable scenarios.")
        return {**state, "scenarios": scenarios, "attempt": 0, "known_issues": []}

    async def node_develop(state: AgentState) -> AgentState:
        attempt = state["attempt"] + 1
        logger.info(f"═══ Agent B │ Playwright Developer  (attempt {attempt}/{MAX_ATTEMPTS}) ═══")
        code = await developer.generate_async(
            scenarios=state["scenarios"],
            fix_report=state.get("fix_report", ""),
            attempt=attempt,
        )

        # Keep the generated code in memory until it is approved by Agent C.
        # Only approved code will be persisted as a full Playwright project.
        return {**state, "generated_code": code, "attempt": attempt}

    def node_critique(state: AgentState) -> AgentState:
        logger.info("═══ Agent C │ Quality Critic ═══")
        result = critic.review(
            scenarios=state["scenarios"],
            code=state["generated_code"],
        )
        approved = result.get("approved", False)
        logger.info(f"  Score: {result.get('score', '?')} | Approved: {approved}")

        if approved:
            return {**state, "status": "approved", "fix_report": ""}

        if state["attempt"] >= MAX_ATTEMPTS:
            issues = [i.get("description", str(i)) for i in result.get("issues", [])]
            logger.warning(f"  Max attempts reached. Known issues: {len(issues)}")
            return {**state, "status": "max_attempts_reached", "known_issues": issues}

        return {**state, "fix_report": result.get("fix_report", ""), "status": "in_progress"}

    def route_after_critique(state: AgentState) -> str:
        if state["status"] in ("approved", "max_attempts_reached"):
            return "done"
        return "develop"

    graph.add_node("extract", node_extract)
    graph.add_node("develop", node_develop)
    graph.add_node("critique", node_critique)

    graph.set_entry_point("extract")
    graph.add_edge("extract", "develop")
    graph.add_edge("develop", "critique")
    graph.add_conditional_edges("critique", route_after_critique,
                                {"done": END, "develop": "develop"})
    return graph


# ── Pipeline entry point ───────────────────────────────────────────────────
import asyncio


async def run_pipeline(pdf_path: str, output_dir: str = "output") -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    logger.info("Initialising vector store with EmbeddingGemma …")
    vs_manager = VectorStoreManager()
    vector_store = vs_manager.create_from_pdf(pdf_path)

    extractor = RequirementExtractor(vector_store=vector_store)
    developer = PlaywrightDeveloper()
    critic = QualityCritic()

    graph = build_graph(extractor, developer, critic)
    compiled = graph.compile()

    initial_state: AgentState = {
        "pdf_path": pdf_path,
        "scenarios": [],
        "generated_code": "",
        "fix_report": "",
        "known_issues": [],
        "attempt": 0,
        "status": "in_progress",
    }

    # Use the async invoke to avoid blocking the event loop during long LLM calls.
    final_state = await compiled.ainvoke(initial_state)

    # ── Save outputs ───────────────────────────────────────────────────────
    scenarios_path = Path(output_dir) / "scenarios.json"
    scenarios_path.write_text(json.dumps(final_state["scenarios"], indent=2), encoding="utf-8")
    logger.info(f"  Scenarios → {scenarios_path}")

    if final_state.get("status") == "approved":
        logger.info("  ✅ Agent C approved the code — writing final Playwright project...")
        _persist_approved_playwright_project(final_state["generated_code"], final_state, Path(output_dir))
    else:
        logger.info("  ⏳ Code not approved (yet) — saving latest draft for review.")
        tests_dir = Path(output_dir) / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)
        _write_playwright_js_files(final_state["generated_code"], tests_dir)
        logger.info(f"  Playwright JS draft → {tests_dir}/")

    if final_state.get("known_issues"):
        issues_path = Path(output_dir) / "KNOWN_ISSUES.md"
        lines = "\n".join(f"- {i}" for i in final_state["known_issues"])
        issues_path.write_text(f"# Known Issues (max attempts reached)\n\n{lines}\n", encoding="utf-8")
        logger.warning(f"  Known issues → {issues_path}")

    logger.info(f"\n✅ Pipeline complete. Status: {final_state['status'].upper()}")


def _write_playwright_js_files(code_block: str, dest: Path) -> None:
    """
    Agent B returns files separated by:
        // ===FILE: path/to/file.js===
    Split and write each one.
    """
    import re
    parts = re.split(r"//\s*===FILE:\s*(.+?)===", code_block)
    if len(parts) < 3:
        # Fallback: single file output
        (dest / "tests.spec.js").write_text(code_block, encoding="utf-8")
        return
    it = iter(parts[1:])
    for filename, content in zip(it, it):
        filepath = dest / filename.strip()
        filepath.parent.mkdir(parents=True, exist_ok=True)
        filepath.write_text(content.strip(), encoding="utf-8")
        logger.info(f"    Wrote {filepath}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAS Test Generator")
    parser.add_argument("pdf", help="Path to requirements PDF")
    parser.add_argument("--output", default="output", help="Output directory")
    args = parser.parse_args()
    asyncio.run(run_pipeline(args.pdf, args.output))
