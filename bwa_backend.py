from __future__ import annotations

import operator
import os
import re
from datetime import date, timedelta
from typing import Annotated, Dict, List, Literal, Optional, TypedDict, Tuple, Type

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

# Groq LLM (LangChain)
from langchain_groq import ChatGroq

# Output parsing fallback
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# =============================================================================
# Advanced Blog Writing Agent (Groq)
# Router → (Tavily Research) → Planner → Workers (fanout) → Reducer → Editor/QA
#
# - Uses Groq via `langchain-groq` (requires GROQ_API_KEY).
# - Research uses Tavily (requires TAVILY_API_KEY) and is optional.
# - Image generation intentionally omitted.
# - Structured-output is attempted via tool/function calling; if unavailable,
#   falls back to JSON-mode parsing using PydanticOutputParser.
# =============================================================================


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: List[str] = Field(..., min_length=3, max_length=7)
    target_words: int = Field(..., description="Target words (120–650).")

    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(6)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


class QAReport(BaseModel):
    major_issues: List[str] = Field(default_factory=list)
    minor_issues: List[str] = Field(default_factory=list)
    fixes_applied: List[str] = Field(default_factory=list)


class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]
    max_results_per_query: int

    # recency
    as_of: str
    recency_days: int

    # workers
    sections: Annotated[List[Tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer / editor
    merged_md: str
    final: str
    qa_report: Optional[dict]


# -----------------------------
# 2) LLM (Groq)
# -----------------------------
def _model_name() -> str:
    # Popular Groq models: llama3-70b-8192, llama3-8b-8192, mixtral-8x7b-32768, gemma2-9b-it, etc.
    return os.getenv("BWA_MODEL", "llama3-70b-8192")

llm = ChatGroq(
    model=_model_name(),
    temperature=float(os.getenv("BWA_TEMPERATURE", "0.5")),
)

# -----------------------------
# 2.1) Robust structured output helper
# -----------------------------
def invoke_structured(schema: Type[BaseModel], messages: List[BaseMessage]) -> BaseModel:
    """
    Try tool/function-calling structured output first.
    If the model/provider doesn't support it, fall back to PydanticOutputParser.
    """
    # 1) Try native structured output
    try:
        return llm.with_structured_output(schema).invoke(messages)
    except Exception:
        pass

    # 2) Fallback: ask for JSON that matches schema and parse it
    parser = PydanticOutputParser(pydantic_object=schema)
    format_instructions = parser.get_format_instructions()

    prompt = ChatPromptTemplate.from_messages(
        messages + [SystemMessage(content="Return ONLY valid JSON that matches the schema.\n" + format_instructions)]
    )
    text = llm.invoke(prompt.format_messages()).content
    return parser.parse(text)


# -----------------------------
# 3) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

If needs_research=true:
- Output 3–10 high-signal, scoped queries.
- For open_book weekly roundup, include queries reflecting last 7 days.
Keep queries short, specific, and de-duplicated.
"""

def router_node(state: State) -> dict:
    decision = invoke_structured(
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {state['as_of']}"),
        ],
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
        "max_results_per_query": decision.max_results_per_query,
    }

def route_next(state: State) -> str:
    return "research" if state["needs_research"] else "planner"


# -----------------------------
# 4) Research (Tavily)
# -----------------------------
def _tavily_search(query: str, max_results: int = 6) -> List[dict]:
    """Return lightweight results. If no key, returns []."""
    if not os.getenv("TAVILY_API_KEY"):
        return []
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults  # type: ignore
        tool = TavilySearchResults(max_results=max_results)
        results = tool.invoke({"query": query})
        out: List[dict] = []
        for r in results or []:
            out.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or r.get("snippet") or "",
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                }
            )
        return out
    except Exception:
        return []


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(str(s)[:10])
    except Exception:
        return None


RESEARCH_SYSTEM = """You are a research synthesizer.

Given raw web search results, produce EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources.
- Normalize published_at to ISO YYYY-MM-DD if reliably inferable; else null (do NOT guess).
- Keep snippets short (<= 240 chars).
- Deduplicate by URL.
"""

def research_node(state: State) -> dict:
    queries = (state.get("queries") or [])[:10]
    raw: List[dict] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=int(state.get("max_results_per_query", 6))))

    if not raw:
        return {"evidence": []}

    pack = invoke_structured(
        EvidencePack,
        [
            SystemMessage(content=RESEARCH_SYSTEM),
            HumanMessage(
                content=(
                    f"As-of date: {state['as_of']}\n"
                    f"Recency days: {state['recency_days']}\n\n"
                    f"Raw results:\n{raw}"
                )
            ),
        ],
    )

    dedup: Dict[str, EvidenceItem] = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence: List[EvidenceItem] = list(dedup.values())

    # For open_book mode: enforce recency window
    if state.get("mode") == "open_book":
        as_of = date.fromisoformat(state["as_of"])
        cutoff = as_of - timedelta(days=int(state["recency_days"]))
        evidence = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]

    return {"evidence": evidence}


# -----------------------------
# 5) Planner (Outline)
# -----------------------------
PLANNER_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- 6–10 tasks, each with goal + 3–7 bullets + target_words.
- Make the flow coherent: hook → core ideas → applied examples → pitfalls → checklist → conclusion.
- Include at least one task that produces a practical artifact: checklist/template/snippet.
- Tags are flexible; do not force a fixed taxonomy.

Grounding rules:
- closed_book: evergreen, do not depend on evidence.
- hybrid: use evidence for up-to-date examples; mark those tasks requires_research=True and requires_citations=True.
- open_book: weekly/news roundup:
  - Set blog_kind="news_roundup"
  - Summarize events + implications; no “how-to build RSS/scraper” tutorials.
  - If evidence is weak, plan must explicitly say so; do not invent events.

Output must match Plan schema.
"""

def planner_node(state: State) -> dict:
    mode = state.get("mode", "closed_book")
    evidence = state.get("evidence", [])

    forced_kind = "news_roundup" if mode == "open_book" else None

    plan = invoke_structured(
        Plan,
        [
            SystemMessage(content=PLANNER_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n\n"
                    f"Evidence:\n{[e.model_dump() for e in evidence][:18]}"
                )
            ),
        ],
    )

    if forced_kind:
        plan.blog_kind = "news_roundup"

    if "Use [Source](URL) inline for external claims; reducer will compile references." not in plan.constraints:
        plan.constraints.append("Use [Source](URL) inline for external claims; reducer will compile references.")

    return {"plan": plan}


# -----------------------------
# 6) Fanout
# -----------------------------
def fanout(state: State):
    assert state["plan"] is not None
    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": state["mode"],
                "as_of": state["as_of"],
                "recency_days": state["recency_days"],
                "plan": state["plan"].model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
            },
        )
        for task in state["plan"].tasks
    ]


# -----------------------------
# 7) Worker (writes one section)
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Constraints:
- Cover ALL bullets in order.
- Target words ±15%.
- Output only section markdown starting with "## <Section Title>".
- Use short paragraphs and concrete examples.
- Where helpful, add a small table or a mini-checklist.

Citations:
- If requires_citations==true OR mode==open_book:
  - Cite ONLY provided Evidence URLs.
  - Use inline Markdown link format: [Source](URL).
  - Do not invent specific numbers, dates, or claims not supported by Evidence.
- If no supporting evidence is available for a bullet that needs it, write: "Not found in provided sources."

Scope guard:
- If blog_kind=="news_roundup", do NOT drift into tutorials. Focus on events + implications.

Code:
- If requires_code==true, include at least one minimal snippet.
"""

def worker_node(payload: dict) -> dict:
    task = Task(**payload["task"])
    plan = Plan(**payload["plan"])
    evidence = [EvidenceItem(**e) for e in payload.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:24]
    )

    section_md = llm.invoke(
        [
            SystemMessage(content=WORKER_SYSTEM),
            HumanMessage(
                content=(
                    f"Blog title: {plan.blog_title}\n"
                    f"Audience: {plan.audience}\n"
                    f"Tone: {plan.tone}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Constraints: {plan.constraints}\n"
                    f"Topic: {payload['topic']}\n"
                    f"Mode: {payload.get('mode')}\n"
                    f"As-of: {payload.get('as_of')} (recency_days={payload.get('recency_days')})\n\n"
                    f"Section title: {task.title}\n"
                    f"Goal: {task.goal}\n"
                    f"Target words: {task.target_words}\n"
                    f"Tags: {task.tags}\n"
                    f"requires_research: {task.requires_research}\n"
                    f"requires_citations: {task.requires_citations}\n"
                    f"requires_code: {task.requires_code}\n"
                    f"Bullets:{bullets_text}\n\n"
                    f"Evidence (ONLY cite these URLs):\n{evidence_text}\n"
                )
            ),
        ]
    ).content.strip()

    return {"sections": [(task.id, section_md)]}


# -----------------------------
# 8) Reducer (merge + references)
# -----------------------------
_SOURCE_LINK_RE = re.compile(r"\[Source\]\((?P<url>[^)]+)\)")

def _compile_references(md: str) -> Tuple[str, List[str]]:
    """Convert inline [Source](URL) to numbered [^n] footnotes and return references list."""
    urls: List[str] = []
    def repl(m: re.Match) -> str:
        url = m.group("url").strip()
        if not url:
            return m.group(0)
        if url not in urls:
            urls.append(url)
        idx = urls.index(url) + 1
        return f"[^ref{idx}]"
    new_md = _SOURCE_LINK_RE.sub(repl, md)
    return new_md, urls

def reducer_node(state: State) -> dict:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("Reducer called without plan.")

    ordered_sections = [md for _, md in sorted(state["sections"], key=lambda x: x[0])]
    body = "\n\n".join(ordered_sections).strip()

    header = f"# {plan.blog_title}\n\n"
    toc = "## Table of Contents\n" + "\n".join(
        f"- [{_strip_hashes(_section_title(s))}](#{_anchor(_strip_hashes(_section_title(s)))})"
        for s in ordered_sections if _section_title(s)
    )

    merged = header + toc + "\n\n" + body + "\n"
    merged2, refs = _compile_references(merged)

    if refs:
        merged2 += "\n## References\n"
        for i, url in enumerate(refs, start=1):
            merged2 += f"[^ref{i}]: {url}\n"

    return {"merged_md": merged2}

def _section_title(section_md: str) -> str:
    for line in section_md.splitlines():
        line = line.strip()
        if line.startswith("## "):
            return line[3:].strip()
    return ""

def _strip_hashes(s: str) -> str:
    return s.strip().lstrip("#").strip()

def _anchor(title: str) -> str:
    t = title.lower().strip()
    t = re.sub(r"[^a-z0-9\s-]+", "", t)
    t = re.sub(r"\s+", "-", t).strip("-")
    return t or "section"


# -----------------------------
# 9) Editor + QA
# -----------------------------
EDITOR_SYSTEM = """You are a meticulous technical editor.

Task:
- Improve clarity, flow, and correctness without changing the meaning.
- Ensure the blog has:
  - A punchy intro (2–4 paragraphs) after the title/ToC
  - A short TL;DR block
  - A practical checklist near the end (if not present, add one)
- If mode==open_book or citations required:
  - Do NOT add new factual claims that require new sources.
  - Keep references intact as footnotes.

Output:
- Return improved Markdown only.
"""

QA_SYSTEM = """You are a strict QA reviewer for a technical blog.

Check for:
- hallucinated claims (especially dates, numbers, specific releases) not supported by citations
- missing sections vs planned structure
- jargon without definition
- weak conclusions
Return a QAReport with actionable issues. Keep it concise.
"""

def editor_node(state: State) -> dict:
    plan = state["plan"]
    assert plan is not None

    md = state.get("merged_md", "")
    improved = llm.invoke(
        [
            SystemMessage(content=EDITOR_SYSTEM),
            HumanMessage(
                content=(
                    f"Mode: {state.get('mode')}\n"
                    f"Blog kind: {plan.blog_kind}\n"
                    f"Tone: {plan.tone}\n"
                    f"Audience: {plan.audience}\n\n"
                    f"Markdown:\n{md}"
                )
            ),
        ]
    ).content.strip()

    qa = invoke_structured(
        QAReport,
        [
            SystemMessage(content=QA_SYSTEM),
            HumanMessage(content=f"Markdown:\n{improved}"),
        ],
    )

    return {"final": improved, "qa_report": qa.model_dump()}


# =============================================================================
# 10) Build graph
# =============================================================================
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("planner", planner_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_node)
g.add_node("editor", editor_node)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "planner": "planner"})
g.add_edge("research", "planner")

g.add_conditional_edges("planner", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", "editor")
g.add_edge("editor", END)

app = g.compile()
