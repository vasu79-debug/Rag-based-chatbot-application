# Demo 8: Autonomous Planner–Executive & Replanning Agent

An autonomous **Plan-and-Solve + Dynamic Replanning** agent built with **LangGraph `StateGraph`**, **FastAPI**, **PostgreSQL**, and **React**.

Unlike a basic ReAct agent (`Demo 6C`) that reacts impulsively one tool call at a time, Demo 8 decouples **strategic planning** from **step-by-step execution** and **closed-loop replanning**.

---

## Architecture

```mermaid
flowchart TD
    User([User Goal]) --> Planner[Planner Node\nStructured Plan]
    Planner --> Executive[Executive Node\nExecute plan[0] Only]
    Executive --> Replanner[Replanner Node\nEvaluate Result & Update Plan]
    Replanner -->|Remaining / Revised Steps| Executive
    Replanner -->|Goal Satisfied| Final([Final Response])
```

- **Planner (`_plan_node`):** Generates a 2–6 step ordered Todo plan using Pydantic structured output (`Plan`) without calling tools.
- **Executive (`_execute_node`):** Executes only the current step (`plan[0]`) using a scoped tool-calling worker (`list_subscriptions`, `list_software_internships`, `get_internship_metrics`, `web_search`, `calculate_math`).
- **Replanner (`_replan_node`):** Evaluates `(input, past_steps, remaining_plan)` and decides whether to finish (`Response`) or adjust the remaining steps (`Plan`).
- **Live Split-Screen UI:** Displays the live Todo checklist on the right (`Pending ⏳`, `Active 🔄`, `Done ✅`) alongside the chat stream on the left.

---

## Quick Start

```bash
cd demo8-planner-agent
./start.sh
```

- **Frontend:** `http://localhost:5179`
- **Backend API:** `http://localhost:8011/docs`
