"""
Base Financial Agent - ReAct pattern with autonomous tool usage.
All specialized agents inherit from this base.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from src.data.schemas import AgentAnalysis, AgentEvidence, Stance
from src.llm.fallback_chain import FallbackLLM
from src.core.json_utils import safe_parse_json, JSONParseError

logger = logging.getLogger(__name__)


class BaseFinancialAgent:
    """
    Base class for all financial analysis agents.
    Implements ReAct (Reasoning + Acting) pattern with tool usage.
    """

    name: str = "base_agent"
    role_description: str = "Financial analyst"
    system_prompt: str = "You are a financial analyst."

    def __init__(
        self,
        llm: FallbackLLM,
        tools: Optional[list[BaseTool]] = None,
        max_tool_calls: int = 10,
    ):
        self.llm = llm
        self.tools = tools or []
        self.max_tool_calls = max_tool_calls
        self._tool_call_log: list[dict] = []

    async def analyze(self, ticker: str, context: Optional[dict] = None) -> AgentAnalysis:
        """
        Run full analysis for a ticker. Uses ReAct loop to collect data and reason.
        """
        start_time = time.time()
        context = context or {}
        self._tool_call_log = []

        try:
            # Step 1: Collect data using tools
            collected_data = await self._collect_data(ticker, context)

            # Step 2: Analyze collected data
            analysis = await self._analyze_data(ticker, collected_data, context)

            # Step 3: Form position
            position = await self._form_position(ticker, analysis, context)

            execution_time = time.time() - start_time

            return AgentAnalysis(
                agent_name=self.name,
                ticker=ticker,
                stance=position["stance"],
                confidence=position["confidence"],
                reasoning=position["reasoning"],
                key_findings=position["key_findings"],
                evidence=[AgentEvidence(**e) for e in position.get("evidence", [])],
                charts=position.get("charts", []),
                tool_calls_log=self._tool_call_log,
                execution_time_seconds=round(execution_time, 2),
            )

        except Exception as e:
            logger.error(f"{self.name} analysis failed for {ticker}: {e}")
            execution_time = time.time() - start_time
            return AgentAnalysis(
                agent_name=self.name,
                ticker=ticker,
                stance=Stance.NEUTRAL,
                confidence=0.0,
                reasoning="Analysis failed due to an internal error",
                key_findings=["Analysis could not be completed — results excluded"],
                execution_time_seconds=round(execution_time, 2),
            )

    async def _collect_data(self, ticker: str, context: dict) -> dict[str, Any]:
        """Execute tools to collect data. Subclasses define which tools to call."""
        collected = {}

        for tool in self.tools:
            if len(self._tool_call_log) >= self.max_tool_calls:
                break

            tool_name = tool.name
            try:
                # Determine tool arguments based on tool name
                kwargs = self._get_tool_kwargs(tool_name, ticker, context)
                if kwargs is None:
                    continue

                logger.info(f"{self.name}: Calling tool {tool_name}")
                result = await tool.ainvoke(kwargs)

                self._tool_call_log.append({
                    "tool": tool_name,
                    "args": kwargs,
                    "status": "success",
                })

                collected[tool_name] = result

            except Exception as e:
                logger.warning(f"{self.name}: Tool {tool_name} failed: {e}")
                self._tool_call_log.append({
                    "tool": tool_name,
                    "status": "error",
                    "error": str(e),
                })

        return collected

    def _get_tool_kwargs(self, tool_name: str, ticker: str, context: dict) -> Optional[dict]:
        """
        Return kwargs for a tool call. Override in subclasses for tool-specific logic.
        Returns None to skip the tool.
        """
        # Default: pass ticker to any tool that accepts it
        return {"ticker": ticker}

    async def _analyze_data(self, ticker: str, data: dict, context: dict) -> dict[str, Any]:
        """
        Use LLM to analyze collected data.
        Subclasses should override to provide domain-specific analysis prompts.
        """
        data_summary = self._summarize_data(data)

        prompt = f"""Analyze the following data for {ticker} and provide your expert assessment.

## Collected Data
{data_summary}

## Your Analysis
Provide a thorough analysis covering:
1. Key observations from the data
2. Bullish signals
3. Bearish signals
4. Overall assessment
5. Confidence level (0.0 to 1.0) with justification

Respond in the following JSON format:
{{
    "observations": ["..."],
    "bullish_signals": ["..."],
    "bearish_signals": ["..."],
    "overall_assessment": "...",
    "confidence": 0.0
}}"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
            temperature=0.3,
        )

        # Use robust JSON parsing that handles common LLM output issues
        default_result = {
            "observations": [response.text[:500] if response.text else "No response"],
            "bullish_signals": [],
            "bearish_signals": [],
            "overall_assessment": response.text[:500] if response.text else "Analysis unavailable",
            "confidence": 0.5,
        }
        return safe_parse_json(response.text, default=default_result)

    async def _form_position(
        self, ticker: str, analysis: dict, context: dict
    ) -> dict[str, Any]:
        """Convert analysis into a formal position with stance and evidence."""
        bullish = len(analysis.get("bullish_signals", []))
        bearish = len(analysis.get("bearish_signals", []))
        confidence = analysis.get("confidence", 0.5)
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.5

        if bullish > bearish * 2 and confidence > 0.7:
            stance = Stance.STRONG_BULLISH
        elif bullish > bearish:
            stance = Stance.BULLISH
        elif bearish > bullish * 2 and confidence > 0.7:
            stance = Stance.STRONG_BEARISH
        elif bearish > bullish:
            stance = Stance.BEARISH
        else:
            stance = Stance.NEUTRAL

        key_findings = (
            analysis.get("bullish_signals", [])[:2]
            + analysis.get("bearish_signals", [])[:2]
            + analysis.get("observations", [])[:1]
        )[:5]

        evidence = []
        for signal in analysis.get("bullish_signals", []) + analysis.get("bearish_signals", []):
            evidence.append({
                "description": signal,
                "source": self.name,
                "confidence": confidence,
            })

        return {
            "stance": stance,
            "confidence": min(max(confidence, 0.0), 1.0),
            "reasoning": analysis.get("overall_assessment", ""),
            "key_findings": key_findings,
            "evidence": evidence[:6],
            "charts": [],
        }

    # Maximum total characters for the LLM data summary to stay within context limits
    _MAX_SUMMARY_CHARS = 12_000

    def _summarize_data(self, data: dict) -> str:
        """Convert collected data dict into a readable summary for the LLM."""
        parts = []
        budget = self._MAX_SUMMARY_CHARS
        for tool_name, result in data.items():
            if budget <= 0:
                parts.append(f"### {tool_name}\n(truncated — summary budget exceeded)")
                continue
            if isinstance(result, dict):
                # Remove large binary data (images)
                clean = {
                    k: v for k, v in result.items()
                    if k not in ("image_base64", "bars") and not isinstance(v, bytes)
                }
                # Truncate long lists
                for k, v in clean.items():
                    if isinstance(v, list) and len(v) > 10:
                        clean[k] = v[:10]
                chunk = f"### {tool_name}\n```json\n{json.dumps(clean, indent=2, default=str)}\n```"
            else:
                chunk = f"### {tool_name}\n{str(result)[:1000]}"
            parts.append(chunk[:budget])
            budget -= len(chunk)

        return "\n\n".join(parts)

    # Debate methods
    async def generate_position_statement(
        self, ticker: str, analysis: AgentAnalysis
    ) -> str:
        """Round 1: Generate initial position statement for debate."""
        prompt = f"""You are the {self.name}. Present your position for {ticker}.

Your analysis found:
- Stance: {analysis.stance.value}
- Confidence: {analysis.confidence}
- Key Findings: {'; '.join(analysis.key_findings)}
- Reasoning: {analysis.reasoning}

Present your position clearly and persuasively with specific data points.
Structure as:
STANCE: {analysis.stance.value}
CONFIDENCE: {analysis.confidence}
KEY_ARGUMENT: [Your strongest argument with data]
SUPPORTING_EVIDENCE: [2-3 specific data points]
RISKS: [Key risks to your thesis]"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
        )
        return response.text

    async def generate_counter_argument(
        self, target_agent: str, target_position: str, own_analysis: AgentAnalysis
    ) -> str:
        """Round 2: Generate counter-argument against another agent's position."""
        prompt = f"""You are the {self.name}. The {target_agent} has stated:

{target_position}

Based on YOUR analysis (stance: {own_analysis.stance.value}, confidence: {own_analysis.confidence}):
- Your findings: {'; '.join(own_analysis.key_findings)}

Provide a focused counter-argument. Be specific. Cite data that contradicts their position.
Structure as:
CHALLENGE: [Specific weakness in their reasoning]
COUNTER_EVIDENCE: [Data from your analysis that contradicts them]
RISK_THEY_MISSED: [Risk factor they overlooked]"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
        )
        return response.text

    async def present_evidence(
        self, ticker: str, analysis: AgentAnalysis, challenges: list[str]
    ) -> str:
        """Round 3: Present evidence responding to challenges."""
        challenges_text = "\n".join(f"- {c}" for c in challenges)

        prompt = f"""You are the {self.name}. You've been challenged on your {analysis.stance.value} position for {ticker}.

Challenges against you:
{challenges_text}

Your evidence:
{'; '.join(e.description for e in analysis.evidence)}

Respond to each challenge with specific data. Then present your updated position.
Structure as:
REBUTTALS: [Address each challenge with data]
STRONGEST_EVIDENCE: [Your most compelling data point]
UPDATED_CONFIDENCE: [Your confidence after hearing all arguments, 0.0-1.0]"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
        )
        return response.text

    async def cast_final_vote(
        self, ticker: str, debate_summary: str, analysis: AgentAnalysis
    ) -> dict[str, Any]:
        """Round 4: Cast final vote after hearing all arguments."""
        prompt = f"""You are the {self.name}. After a full debate about {ticker}:

{debate_summary}

Your original stance: {analysis.stance.value} (confidence: {analysis.confidence})

Cast your FINAL vote. Consider all arguments you've heard.
Respond as JSON:
{{
    "final_vote": "BUY" or "HOLD" or "SELL",
    "final_confidence": 0.0 to 1.0,
    "key_reason": "Single most important reason",
    "dissent_note": "Any remaining concern even if you agree with majority"
}}"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
            temperature=0.2,
        )

        # Use robust JSON parsing with default fallback
        default_result = {
            "final_vote": "HOLD",
            "final_confidence": 0.5,
            "key_reason": response.text[:200] if response.text else "No response",
            "dissent_note": "",
        }
        return safe_parse_json(response.text, default=default_result)
