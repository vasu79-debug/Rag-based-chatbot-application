import ast
import json
import operator
import logging
from typing import Optional
from langchain_core.tools import tool
from sqlalchemy import create_engine, text

from config import settings

logger = logging.getLogger("demo8.tools")

_engine = create_engine(settings.DATABASE_URL, pool_pre_ping=True)


@tool
def list_subscriptions() -> str:
    """Retrieve all subscription records from the local PostgreSQL database."""
    try:
        with _engine.connect() as conn:
            rows = conn.execute(text("SELECT * FROM subscriptions ORDER BY id ASC")).mappings().all()
            return json.dumps({"status": "success", "count": len(rows), "subscriptions": [dict(r) for r in rows]}, default=str)
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Database error: {e}"})


@tool
def list_software_internships(status: str = "") -> str:
    """Retrieve software internship records from PostgreSQL. Optional filter: status ('Active', 'Shortlisted', 'Completed')."""
    try:
        with _engine.connect() as conn:
            if status.strip():
                rows = conn.execute(
                    text("SELECT id, candidate_name, track_role, college_university, duration_months, stipend_monthly, status, mentor FROM software_internships WHERE LOWER(status) = LOWER(:s) ORDER BY id ASC"),
                    {"s": status.strip()},
                ).mappings().all()
            else:
                rows = conn.execute(
                    text("SELECT id, candidate_name, track_role, college_university, duration_months, stipend_monthly, status, mentor FROM software_internships ORDER BY id ASC")
                ).mappings().all()
            return json.dumps({"status": "success", "count": len(rows), "internships": [dict(r) for r in rows]}, default=str)
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Database error: {e}"})


@tool
def get_internship_metrics() -> str:
    """Get aggregated summary metrics for software internships: total interns, active count, total monthly stipend burn, and breakdown by track."""
    try:
        with _engine.connect() as conn:
            rows = conn.execute(
                text("SELECT status, track_role, stipend_monthly FROM software_internships")
            ).mappings().all()
            if not rows:
                return json.dumps({"status": "success", "message": "No internship records found."})
            active = [r for r in rows if str(r["status"]).lower() == "active"]
            total_burn = sum(float(r["stipend_monthly"] or 0) for r in active)
            avg_stipend = total_burn / len(active) if active else 0.0
            by_status = {}
            by_track = {}
            for r in rows:
                by_status[r["status"]] = by_status.get(r["status"], 0) + 1
                by_track[r["track_role"]] = by_track.get(r["track_role"], 0) + 1
            return json.dumps({
                "status": "success",
                "total_interns": len(rows),
                "active_interns": len(active),
                "total_monthly_stipend_burn": round(total_burn, 2),
                "average_active_stipend": round(avg_stipend, 2),
                "by_status": by_status,
                "by_track": by_track,
            })
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Database error: {e}"})


@tool
def web_search(query: str) -> str:
    """Search the web for market benchmarks, pricing, or external information using DuckDuckGo."""
    try:
        from ddgs import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return json.dumps({"status": "error", "message": f"No web results found for '{query}'."})
        formatted = [
            {"title": r.get("title", ""), "snippet": r.get("body", ""), "url": r.get("href", "")}
            for r in results
        ]
        return json.dumps({"status": "success", "query": query, "results": formatted})
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Web search unavailable: {e}"})


_ALLOWED_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculate_math(expression: str) -> str:
    """Safely evaluate a mathematical expression (e.g. '59000 * 12' or '(149 + 119 + 199) * 0.2')."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
        return json.dumps({"status": "success", "expression": expression, "result": round(float(result), 4)})
    except Exception as e:
        return json.dumps({"status": "error", "message": f"Invalid math expression: {e}"})


ALL_TOOLS = [
    list_subscriptions,
    list_software_internships,
    get_internship_metrics,
    web_search,
    calculate_math,
]
