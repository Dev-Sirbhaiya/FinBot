"""
Analysis Routes - Full pipeline analysis endpoints with WebSocket progress.
Secure error handling to prevent information leakage.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect

from src.api.dependencies import get_orchestrator, get_task_manager
from src.api.schemas import (
    AnalysisRequestBody,
    ErrorResponse,
    TaskCreatedResponse,
    TaskListResponse,
    TaskStatusResponse,
)
from src.core.error_sanitizer import sanitize_error_message
from src.data.schemas import AnalysisStatus
from src.output.memo_generator import InvestmentMemoGenerator
from src.output.pdf_generator import PDFGenerator

logger = logging.getLogger(__name__)

router = APIRouter()

# Regex for valid ticker symbols (supports formats like AAPL, BRK.B, BRK-A, $SPX)
TICKER_PATTERN = re.compile(r'^\$?[A-Z]{1,5}([.-][A-Z]{1,2})?$', re.IGNORECASE)


def validate_ticker(ticker: str) -> str:
    """Validate and normalize a ticker symbol."""
    ticker = ticker.upper().strip()
    if not TICKER_PATTERN.match(ticker):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid ticker symbol: {ticker}. Supported formats: AAPL, BRK.B, BRK-A, $SPX"
        )
    return ticker


@router.post(
    "/analyze",
    response_model=TaskCreatedResponse,
    responses={400: {"model": ErrorResponse}},
    summary="Start full analysis pipeline",
)
async def start_analysis(
    body: AnalysisRequestBody,
    background_tasks: BackgroundTasks,
):
    """
    Start a full analysis pipeline for a ticker.
    Returns a task_id for tracking progress via polling or WebSocket.
    """
    ticker = validate_ticker(body.ticker)

    task_manager = get_task_manager()

    # H12: Atomic concurrent limit via create_task_if_allowed
    task_id = str(uuid.uuid4())
    created = await task_manager.create_task_if_allowed(task_id, ticker)
    if not created:
        raise HTTPException(status_code=429, detail="Too many concurrent analyses. Please wait.")

    # Launch analysis in background
    background_tasks.add_task(_run_analysis_background, task_id, ticker, body)

    return TaskCreatedResponse(
        task_id=task_id,
        ticker=ticker,
        status=AnalysisStatus.PENDING.value,
        websocket_url=f"/api/v1/ws/analysis/{task_id}",
        created_at=datetime.now(timezone.utc),
    )


async def _run_analysis_background(task_id: str, ticker: str, body: AnalysisRequestBody):
    """Background task that runs the full orchestration pipeline."""
    task_manager = get_task_manager()
    orchestrator = get_orchestrator()

    try:
        result = await orchestrator.run_full_analysis(
            ticker=ticker,
            task_id=task_id,
            depth=body.depth,
            enable_ml=body.enable_ml,
            enable_rl_validation=body.enable_rl_validation,
            selected_agents=body.agents,
            progress_callback=task_manager.progress_callback_for(task_id),
        )
        await task_manager.set_result(task_id, result)
    except Exception as e:
        logger.error(f"Background analysis failed: {e}", exc_info=True)
        from src.data.schemas import ProgressEvent
        # Sanitize error message to prevent information leakage
        safe_message = sanitize_error_message(str(e))
        await task_manager.update_task(ProgressEvent(
            task_id=task_id,
            event_type="error",
            status=AnalysisStatus.FAILED,
            progress_pct=0,
            message=f"Analysis failed: {safe_message}",
        ))


@router.get(
    "/analyze/tasks",
    response_model=TaskListResponse,
    summary="List recent analysis tasks",
)
async def list_tasks(limit: int = 20, status: str = None):
    # H16: Bound limit to prevent huge responses
    """List recent analysis tasks with optional status filter."""
    limit = min(max(limit, 1), 100)
    task_manager = get_task_manager()

    status_filter = None
    if status:
        try:
            status_filter = AnalysisStatus(status)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid status '{status}'. Valid values: {[s.value for s in AnalysisStatus]}"
            )

    tasks = await task_manager.list_tasks(limit=limit, status=status_filter)

    return TaskListResponse(
        tasks=[TaskStatusResponse(**t) for t in tasks],
        total=len(tasks),
    )


@router.get(
    "/analyze/{task_id}",
    summary="Get analysis status and results",
)
async def get_analysis(task_id: str):
    """Get the status and results of an analysis task."""
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")

    response = task.to_dict()

    # Include full result if completed
    if task.result:
        result_data = task.result.model_dump(mode="json")
        response["result"] = result_data

    return response


@router.get(
    "/analyze/{task_id}/full",
    summary="Get comprehensive analysis with all details",
)
async def get_full_analysis(task_id: str):
    """
    Get the full analysis result with all details for the dashboard:
    - Agent analyses with reasoning
    - Debate rounds and consensus
    - ML predictions with per-model breakdown and explanations
    - RL validation with trade log and paper portfolio
    - Recommendation blending details (LLM + ML + RL weights)
    - Paper portfolio summary with transaction costs
    """
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.result:
        raise HTTPException(status_code=400, detail="Analysis not yet completed")

    r = task.result
    response = {
        "task_id": r.task_id,
        "ticker": r.ticker,
        "status": r.status.value,
        "recommendation": r.recommendation.value if r.recommendation else None,
        "confidence": r.confidence,
        "total_execution_time_seconds": r.total_execution_time_seconds,

        # Blending transparency
        "blending_details": r.blending_details,

        # Agent analyses
        "agent_analyses": [
            {
                "agent_name": a.agent_name,
                "stance": a.stance.value,
                "confidence": a.confidence,
                "reasoning": a.reasoning,
                "key_findings": a.key_findings,
                "evidence": [e.model_dump(mode="json") for e in a.evidence],
                "execution_time_seconds": a.execution_time_seconds,
                "llm_provider_used": a.llm_provider_used,
            }
            for a in r.agent_analyses
        ],

        # Debate
        "debate": None,

        # ML prediction
        "ml_prediction": None,

        # RL validation
        "rl_validation": None,

        # Paper portfolio
        "paper_portfolio": None,
    }

    # Debate details
    if r.debate_result:
        d = r.debate_result
        response["debate"] = {
            "total_rounds": d.total_rounds,
            "rounds": [
                {
                    "round_number": rd.round_number,
                    "round_type": rd.round_type,
                    "entries": rd.entries,
                }
                for rd in d.rounds
            ],
            "consensus": {
                "recommendation": d.consensus.recommendation.value,
                "confidence": d.consensus.confidence,
                "vote_breakdown": d.consensus.vote_breakdown,
                "dissenting_views": d.consensus.dissenting_views,
                "key_arguments_for": d.consensus.key_arguments_for,
                "key_arguments_against": d.consensus.key_arguments_against,
            },
            "agent_final_positions": d.agent_final_positions,
        }

    # ML prediction details
    if r.ml_prediction:
        p = r.ml_prediction
        response["ml_prediction"] = {
            "ensemble_direction": p.ensemble_direction.value,
            "ensemble_magnitude": p.ensemble_magnitude,
            "ensemble_confidence": p.ensemble_confidence,
            "prediction_horizon_days": p.prediction_horizon_days,
            "prediction_std": p.prediction_std,
            "model_predictions": [
                {
                    "model_name": m.model_name,
                    "direction": m.direction.value,
                    "magnitude": m.magnitude,
                    "confidence": m.confidence,
                }
                for m in p.model_predictions
            ],
            "model_weights": p.model_weights,
            "explanation": p.explanation,
        }

    # RL validation details
    if r.rl_validation:
        v = r.rl_validation
        response["rl_validation"] = {
            "validation_passed": v.validation_passed,
            "agreement_score": v.agreement_score,
            "rl_total_return": v.rl_total_return,
            "rl_sharpe_ratio": v.rl_sharpe_ratio,
            "rl_max_drawdown": v.rl_max_drawdown,
            "rl_avg_position": v.rl_avg_position,
            "reason": v.reason,
            "trade_log": [t.model_dump(mode="json") for t in v.trade_log],
            "paper_portfolio_summary": v.paper_portfolio_summary,
        }

    # Paper portfolio
    try:
        from src.rl.paper_portfolio import PaperPortfolioStore
        store = PaperPortfolioStore.get_instance()
        portfolio = store.get(r.ticker.lower())
        response["paper_portfolio"] = portfolio.get_summary()
    except Exception as e:
        logger.debug(f"Paper portfolio lookup failed for {r.ticker}: {e}")

    return response


@router.get(
    "/analyze/{task_id}/memo",
    summary="Get investment memo JSON",
)
async def get_analysis_memo(task_id: str):
    """Get the structured investment memo for a completed analysis."""
    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.result:
        raise HTTPException(status_code=400, detail="Analysis not yet completed")

    memo_gen = InvestmentMemoGenerator()
    memo = memo_gen.generate_memo(task.result)
    return memo


@router.get(
    "/analyze/{task_id}/pdf",
    summary="Download PDF investment memo",
)
async def get_analysis_pdf(task_id: str):
    """Download the PDF investment memo for a completed analysis."""
    from fastapi.responses import Response

    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        raise HTTPException(status_code=404, detail="Task not found")
    if not task.result:
        raise HTTPException(status_code=400, detail="Analysis not yet completed")

    memo_gen = InvestmentMemoGenerator()
    memo = memo_gen.generate_memo(task.result)

    pdf_gen = PDFGenerator()
    # M18: PDF generation is CPU-bound — run in executor to avoid blocking the event loop
    import asyncio
    loop = asyncio.get_running_loop()
    pdf_bytes = await loop.run_in_executor(None, pdf_gen.generate_pdf, memo)

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename=MAIS_{task.ticker}_memo.pdf"
        },
    )



@router.websocket("/ws/analysis/{task_id}")
async def analysis_websocket(websocket: WebSocket, task_id: str):
    """WebSocket endpoint for real-time analysis progress updates.

    Authentication: the client must send the API key as the **first message**
    after connecting (not in query params, which get logged).  Format:
    {"api_key": "<key>"} or just the raw key string.
    """
    from src.api.auth import _get_configured_api_key
    configured_key = _get_configured_api_key()

    await websocket.accept()

    # --- Authenticate via first message (C8+C9) ---
    if configured_key:
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=10.0)
            # Accept JSON {"api_key": "..."} or plain string
            try:
                msg = json.loads(raw)
                client_key = msg.get("api_key", "") if isinstance(msg, dict) else str(msg)
            except (json.JSONDecodeError, TypeError):
                client_key = raw.strip()
            if not secrets.compare_digest(client_key, configured_key):
                await websocket.send_json({"error": "Unauthorized"})
                await websocket.close(code=4003, reason="Unauthorized")
                return
        except asyncio.TimeoutError:
            await websocket.close(code=4003, reason="Auth timeout")
            return

    task_manager = get_task_manager()
    task = await task_manager.get_task(task_id)

    if not task:
        await websocket.send_json({"error": "Task not found"})
        await websocket.close()
        return

    queue = await task_manager.subscribe(task_id)

    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                await websocket.send_json(event.model_dump(mode="json"))

                # Close when analysis is done
                if event.status in (AnalysisStatus.COMPLETED, AnalysisStatus.FAILED):
                    break
            except asyncio.TimeoutError:
                # Send keepalive
                await websocket.send_json({"type": "ping"})
    except WebSocketDisconnect:
        logger.debug(f"WebSocket disconnected for task {task_id}")
    finally:
        await task_manager.unsubscribe(task_id, queue)
