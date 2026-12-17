import json
import logging
import operator
from typing import Annotated, AsyncGenerator, List, Tuple, TypedDict, Union

from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel, Field

from config import settings
from tools import ALL_TOOLS

logger = logging.getLogger("demo8.planner_graph")


def _build_llm():
    provider = settings.AI_PROVIDER.lower()
    if provider == "groq":
        return ChatGroq(
            model=settings.AI_DEFAULT_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=settings.AI_TEMPERATURE,
        )
    if provider == "deepseek":
        return ChatOpenAI(
            model=settings.AI_DEFAULT_MODEL or "deepseek-chat",
            api_key=settings.DEEPSEEK_API_KEY,
            base_url="https://api.deepseek.com",
            temperature=settings.AI_TEMPERATURE,
        )
    if provider == "openrouter":
        return ChatOpenAI(
            model=settings.AI_DEFAULT_MODEL,
            api_key=settings.OPENROUTER_API_KEY,
            base_url="https://openrouter.ai/api/v1",
            temperature=settings.AI_TEMPERATURE,
        )
    return ChatOpenAI(
        model=settings.AI_DEFAULT_MODEL,
        api_key=settings.OPENAI_API_KEY,
        temperature=settings.AI_TEMPERATURE,
    )


# ---------------------------------------------------------------------------
# Structured Output Schemas (Planner & Replanner)
# ---------------------------------------------------------------------------
class Plan(BaseModel):
    """Ordered list of atomic steps to achieve the user's objective."""
    steps: List[str] = Field(
        description="Ordered, concrete steps to follow. Keep between 2 and 6 steps."
    )


class Response(BaseModel):
    """Final synthesized answer to the user once the goal is achieved."""
    response: str = Field(
        description="Clear, well-structured final answer grounded in the executed step results."
    )


class Act(BaseModel):
    """Replanner decision: either return the final Response or an updated Plan."""
    action: Union[Response, Plan] = Field(
        description="Use Response if all needed information is gathered and ready to answer. Use Plan if further steps or recovery actions are needed."
    )


# ---------------------------------------------------------------------------
# Graph State
# ---------------------------------------------------------------------------
class PlanExecuteState(TypedDict):
    input: str
    plan: List[str]
    past_steps: Annotated[List[Tuple[str, str]], operator.add]
    replan_count: int
    response: str


class PlannerExecutiveApp:
    def __init__(self):
        self.llm = _build_llm()
        self.planner_llm = self.llm.with_structured_output(Plan)
        self.replanner_llm = self.llm.with_structured_output(Act)
        self.executive_agent = create_react_agent(
            self.llm,
            tools=ALL_TOOLS,
            prompt=(
                "You are an Executive Worker executing ONE specific step from a larger plan. "
                "Use the available tools (PostgreSQL subscription/internship tools, web_search, calculate_math) "
                "to complete ONLY the assigned current step accurately. "
                "Return a concise, factual summary of what you found or computed."
            ),
        )
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(PlanExecuteState)

        workflow.add_node("planner", self._plan_node)
        workflow.add_node("executive", self._execute_node)
        workflow.add_node("replanner", self._replan_node)

        workflow.add_edge(START, "planner")
        workflow.add_edge("planner", "executive")
        workflow.add_edge("executive", "replanner")
        workflow.add_conditional_edges(
            "replanner",
            self._should_end,
            {"executive": "executive", END: END},
        )
        return workflow.compile()

    async def _plan_node(self, state: PlanExecuteState) -> dict:
        prompt = (
            f"Create a concise, ordered step-by-step plan (2 to {settings.MAX_PLAN_STEPS} steps) "
            f"to accomplish the user's objective.\n"
            f"Available capabilities: PostgreSQL queries for subscriptions and software_internships, "
            f"web_search for external market benchmarks, and calculate_math for exact arithmetic.\n"
            f"Do NOT include redundant steps; each step should be actionable by a worker.\n\n"
            f"User Objective: {state['input']}"
        )
        plan_obj: Plan = await self.planner_llm.ainvoke([HumanMessage(content=prompt)])
        steps = plan_obj.steps[: settings.MAX_PLAN_STEPS] or [state["input"]]
        logger.info(f"📋 Planner created {len(steps)} steps: {steps}")
        return {"plan": steps, "replan_count": 0}

    async def _execute_node(self, state: PlanExecuteState) -> dict:
        plan = state.get("plan", [])
        if not plan:
            return {"past_steps": [("No remaining steps", "Nothing to execute.")]}

        current_step = plan[0]
        past_summary = "\n".join(
            f"- {s}: {r[:300]}" for s, r in state.get("past_steps", [])
        ) or "None yet."

        task_prompt = (
            f"Overall Objective: {state['input']}\n"
            f"Completed Steps So Far:\n{past_summary}\n\n"
            f"YOUR CURRENT STEP TO EXECUTE NOW:\n{current_step}"
        )
        logger.info(f"⚙️ Executive running step: {current_step}")
        result = await self.executive_agent.ainvoke(
            {"messages": [HumanMessage(content=task_prompt)]},
            config={"recursion_limit": 12},
        )
        step_output = result["messages"][-1].content
        return {"past_steps": [(current_step, str(step_output))]}

    async def _replan_node(self, state: PlanExecuteState) -> dict:
        replan_count = state.get("replan_count", 0) + 1
        remaining = state.get("plan", [])[1:]
        past_text = "\n".join(
            f"{idx+1}. Step: {s}\n   Result: {r}"
            for idx, (s, r) in enumerate(state.get("past_steps", []))
        )

        # Safety circuit breaker
        if replan_count >= settings.MAX_REPLANS or not remaining:
            if not remaining:
                synth_prompt = (
                    f"Synthesize a clear, structured final response for the user's objective using ONLY the verified results below.\n\n"
                    f"Objective: {state['input']}\n\nExecuted Steps:\n{past_text}"
                )
                final_msg = await self.llm.ainvoke([HumanMessage(content=synth_prompt)])
                return {"response": final_msg.content, "plan": [], "replan_count": replan_count}

        prompt = (
            f"You are the Replanner. Review the objective, completed steps, and remaining plan.\n"
            f"If the objective is fully answered by the completed steps, return a `Response` with the complete final answer.\n"
            f"If more steps are needed—or if a previous step failed and you need to adjust the remaining plan—return an updated `Plan` containing ONLY the remaining steps still to do.\n\n"
            f"Objective: {state['input']}\n\n"
            f"Completed Steps:\n{past_text}\n\n"
            f"Remaining Plan:\n{json.dumps(remaining)}"
        )

        decision: Act = await self.replanner_llm.ainvoke([HumanMessage(content=prompt)])
        if isinstance(decision.action, Response):
            logger.info("✅ Replanner decided task is complete.")
            return {"response": decision.action.response, "plan": [], "replan_count": replan_count}

        new_steps = decision.action.steps[: settings.MAX_PLAN_STEPS]
        logger.info(f"🔄 Replanner updated remaining plan ({len(new_steps)} steps): {new_steps}")
        return {"plan": new_steps, "replan_count": replan_count}

    def _should_end(self, state: PlanExecuteState) -> str:
        if state.get("response"):
            return END
        if not state.get("plan"):
            return END
        if state.get("replan_count", 0) >= settings.MAX_REPLANS:
            return END
        return "executive"

    def get_history(self, session_id: str) -> SQLChatMessageHistory:
        db_path = settings.BASE_DIR / "data" / "chat_history.db"
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return SQLChatMessageHistory(
            session_id=session_id,
            connection=f"sqlite:///{db_path}",
        )

    async def astream_plan(self, question: str, session_id: str) -> AsyncGenerator[dict, None]:
        history = self.get_history(session_id)
        history.add_user_message(question)

        initial_state: PlanExecuteState = {
            "input": question,
            "plan": [],
            "past_steps": [],
            "replan_count": 0,
            "response": "",
        }

        final_response = ""
        current_step_text = ""

        async for event in self.graph.astream(initial_state, stream_mode="updates"):
            if "planner" in event:
                steps = event["planner"].get("plan", [])
                yield {"type": "plan_created", "steps": steps}
                if steps:
                    current_step_text = steps[0]
                    yield {"type": "step_started", "step": current_step_text}

            elif "executive" in event:
                past = event["executive"].get("past_steps", [])
                if past:
                    step_name, step_res = past[-1]
                    yield {"type": "step_completed", "step": step_name, "result": step_res}

            elif "replanner" in event:
                rep = event["replanner"]
                if rep.get("response"):
                    final_response = rep["response"]
                elif rep.get("plan"):
                    new_steps = rep["plan"]
                    yield {"type": "plan_updated", "remaining_steps": new_steps}
                    current_step_text = new_steps[0]
                    yield {"type": "step_started", "step": current_step_text}

        if not final_response:
            final_response = "Completed the planned steps."

        history.add_ai_message(final_response)
        yield {"type": "complete", "final_message": final_response}


planner_app = PlannerExecutiveApp()
