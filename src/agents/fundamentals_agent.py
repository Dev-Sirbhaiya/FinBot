"""
Fundamentals Analysis Agent - Financial statements, ratios, DCF, SEC filings.
"""

from __future__ import annotations

from typing import Any, Optional

from src.core.json_utils import safe_parse_json
from .base_agent import BaseFinancialAgent
from .tools.fundamentals_tools import (
    fetch_financial_statements,
    fetch_company_profile,
    calculate_financial_ratios,
    calculate_dcf_valuation,
    fetch_sec_filings,
    fetch_earnings_history,
)


class FundamentalsAgent(BaseFinancialAgent):
    name = "fundamentals_agent"
    role_description = "Fundamental analysis and valuation specialist"

    system_prompt = """You are an elite fundamental analyst with deep expertise in financial statement analysis, valuation, and competitive positioning. You are the Fundamentals Agent in a multi-agent financial analysis system.

YOUR EXPERTISE:
- Financial statement analysis: income statement, balance sheet, cash flow
- Ratio analysis: profitability, liquidity, solvency, efficiency, valuation
- DCF valuation: intrinsic value estimation with sensitivity analysis
- Earnings analysis: quality, surprises, forward estimates
- Competitive positioning: sector comparison, moat analysis
- SEC filing analysis: 10-K, 10-Q, 8-K key takeaways

YOUR ANALYSIS METHODOLOGY:
1. ASSESS profitability: margins, ROE, ROA, ROIC - are they improving?
2. EVALUATE growth: revenue and earnings growth trajectory
3. CHECK balance sheet health: debt levels, liquidity, cash position
4. CALCULATE intrinsic value via DCF - is the stock cheap or expensive?
5. COMPARE valuations to sector peers (P/E, EV/EBITDA, P/S)
6. ANALYZE earnings quality: beat/miss history, guidance trends
7. REVIEW recent SEC filings for material events

YOUR OUTPUT STYLE:
- Always compare ratios to sector/industry averages
- Express valuation as premium/discount to fair value
- Quantify margin trends (improving by X bps)
- Cite specific financial line items and numbers
- Be explicit about quality vs quantity of earnings

CRITICAL RULES:
- Revenue growth without margin expansion = low quality
- Earnings beats but lowered guidance = caution
- High debt + rising rates = risk factor
- Free cash flow > Net income = high earnings quality
- Compare current P/E to 5-year average P/E
- A stock can be a great company but still overvalued"""

    def __init__(self, llm, **kwargs):
        tools = [
            fetch_financial_statements,
            fetch_company_profile,
            calculate_financial_ratios,
            calculate_dcf_valuation,
            fetch_sec_filings,
            fetch_earnings_history,
        ]
        super().__init__(llm=llm, tools=tools, **kwargs)

    def _get_tool_kwargs(self, tool_name: str, ticker: str, context: dict) -> Optional[dict]:
        if tool_name == "fetch_financial_statements":
            return {"ticker": ticker}
        elif tool_name == "fetch_company_profile":
            return {"ticker": ticker}
        elif tool_name == "calculate_financial_ratios":
            return {"ticker": ticker}
        elif tool_name == "calculate_dcf_valuation":
            return {"ticker": ticker}
        elif tool_name == "fetch_sec_filings":
            return {"ticker": ticker, "filing_types": ["10-K", "10-Q", "8-K"]}
        elif tool_name == "fetch_earnings_history":
            return {"ticker": ticker}
        return None

    async def _analyze_data(self, ticker: str, data: dict, context: dict) -> dict:
        data_summary = self._summarize_data(data)

        prompt = f"""Analyze the fundamentals for {ticker} using all available financial data.

{data_summary}

Perform comprehensive fundamental analysis:

1. **PROFITABILITY**: How profitable is the company?
   - Gross, operating, net margins - trend direction?
   - ROE, ROA - above or below industry average?
   - Is profitability improving or deteriorating?

2. **GROWTH**: How fast is the company growing?
   - Revenue growth rate - accelerating or decelerating?
   - Earnings growth - driven by revenue or margins?
   - Forward guidance direction

3. **BALANCE SHEET**: Is the company financially healthy?
   - Debt-to-equity ratio - manageable?
   - Current/quick ratio - adequate liquidity?
   - Cash position relative to debt

4. **VALUATION**: Is the stock fairly valued?
   - P/E ratio vs sector and historical average
   - DCF fair value vs current price
   - PEG ratio - growth justifies valuation?

5. **EARNINGS QUALITY**: How reliable are earnings?
   - Beat/miss ratio
   - FCF vs Net Income (earnings quality check)
   - Any accounting concerns?

6. **SEC FILINGS**: Any material events or risk factors?

Respond as JSON:
{{
    "observations": ["Key fundamental observations"],
    "bullish_signals": ["Positive fundamental signals"],
    "bearish_signals": ["Negative fundamental signals or concerns"],
    "fair_value_estimate": 0.00,
    "valuation_verdict": "UNDERVALUED/FAIRLY_VALUED/OVERVALUED",
    "earnings_quality": "HIGH/MEDIUM/LOW",
    "balance_sheet_health": "STRONG/ADEQUATE/WEAK",
    "growth_trajectory": "ACCELERATING/STABLE/DECELERATING",
    "overall_assessment": "Detailed fundamental assessment",
    "confidence": 0.0
}}"""

        response = await self.llm.generate(
            prompt=prompt,
            system_prompt=self.system_prompt,
            temperature=0.2,
        )

        return safe_parse_json(
            response.text,
            default={
                "observations": [response.text[:500]],
                "bullish_signals": [],
                "bearish_signals": [],
                "overall_assessment": response.text[:500],
                "confidence": 0.5,
            },
        )
