"""
Debate Routes - Run and retrieve multi-agent debate results.
"""

from __future__ import annotations

import logging
import uuid

from fastapi import APIRouter, HTTPException

from src.api.dependencies import get_orchestrator, get_task_manager
from src.api.schemas import DebateRequestBody

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/debate/run",
    summary="Run debate on existing agent results",
)
async def run_debate(body: DebateRequestBody):
    """
    Run a multi-round debate. If task_id is provided, uses existing agent results.
    Otherwise runs agents first then debates.
    """
    ticker = body.ticker.upper().strip()
    orchestrator = get_orchestrator()
    task_manager = get_task_manager()

    agent_analyses = None

    # Try to get existing results
    if body.task_id:
        task = await task_manager.get_task(body.task_id)
        if task and task.result and task.result.agent_analyses:
            agent_analyses = task.result.agent_analyses

    # If no existing results, run agents first
    if not agent_analyses:
        logger.info(f"Running agents for debate on {ticker}")
        agent_analyses = await orchestrator._run_agents(
            task_id=f"debate_{uuid.uuid4().hex[:8]}",
            ticker=ticker,
            selected_agents=None,
        )

    # Run debate
    from src.debate.debate_engine import DebateEngine
    agent_map = {a.name: a for a in orchestrator.agents}
    debate_agents = [
        agent_map[a.agent_name]
        for a in agent_analyses
        if a.agent_name in agent_map
    ]

    debate_engine = DebateEngine(agents=debate_agents)
    debate_result = await debate_engine.run_debate(ticker, agent_analyses)

    return {
        "ticker": ticker,
        "total_rounds": debate_result.total_rounds,
        "rounds": [r.model_dump() for r in debate_result.rounds],
        "consensus": debate_result.consensus.model_dump(),
        "agent_final_positions": debate_result.agent_final_positions,
    }


@router.get(
    "/debate/{task_id}/log",
    summary="Get full debate log for an analysis",
)
async def get_debate_log(task_id: str):
    """Get the full debate log from a completed analysis."""
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.result:
        raise HTTPException(status_code=400, detail="Analysis not yet completed")
    if not task.result.debate_result:
        raise HTTPException(status_code=400, detail="No debate results available")

    debate = task.result.debate_result
    return {
        "ticker": debate.ticker,
        "total_rounds": debate.total_rounds,
        "rounds": [r.model_dump(mode="json") for r in debate.rounds],
        "consensus": debate.consensus.model_dump(mode="json"),
        "agent_final_positions": debate.agent_final_positions,
    }
