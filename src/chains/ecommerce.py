"""Task 1 LCEL Chain: Medium-Criticality E-Commerce Automation."""

from __future__ import annotations

from typing import Any, Optional

from langchain_core.runnables import Runnable

from src.chains.base import ChainExecutionResult, execute_structured_task
from src.config import Settings
from src.prompts.task1_prompt import DEFAULT_TASK1_QUESTION, build_task1_prompt
from src.schemas import (
    EcommerceAutomationAnalysis,
    EcommerceRisk,
    EcommerceUseCase,
    FeasibilityAssessment,
    HumanApprovalMechanism,
    RealWorldExample,
)


def build_mock_ecommerce_analysis(task_question: str) -> EcommerceAutomationAnalysis:
    """Return a deterministic, schema-validated mock response for offline testing."""
    return EcommerceAutomationAnalysis(
        task_question=task_question,
        criticality_level="medium",
        can_automate_with_ai=True,
        executive_summary=(
            "Medium-criticality e-commerce tasks can be automated reliably with AI as long as "
            "the model stays inside clear boundaries. Routine triage, catalog cleanup, and "
            "drafting work well under automation, while refunds, price changes, and account "
            "actions still need hard server-side rules and human approval above set thresholds."
        ),
        feasibility_assessment=FeasibilityAssessment(
            verdict="feasible_with_guardrails",
            readiness_score=8,
            summary=(
                "The technology is ready when backed by clean catalog/order data and a separate "
                "rule engine. Because medium-risk mistakes are mostly financial or UX issues "
                "rather than safety hazards, dollar caps and approval queues keep them contained."
            ),
            prerequisites=[
                "Up-to-date product catalog, order tracking APIs, and written return policies.",
                "Server-side rule checks for refund caps, price floors, and rate limits.",
                "Audit logs, role-based permissions, and fast routing to human support agents.",
            ],
        ),
        use_cases=[
            EcommerceUseCase(
                name="Customer Support Triage and Order Updates",
                workflow_area="Customer Support",
                description=(
                    "Reads incoming support tickets, pulls live shipping status from read-only "
                    "APIs, drafts replies, and issues small pre-approved shipping credits."
                ),
                automation_boundary=(
                    "Handles order status questions and credits up to $25; damaged high-value "
                    "items or repeated complaints go straight to a human agent."
                ),
                expected_benefit="Cuts wait times on routine tickets while keeping replies consistent.",
            ),
            EcommerceUseCase(
                name="Product Catalog Cleanup and Tagging",
                workflow_area="Catalog Management",
                description=(
                    "Extracts structured fields like size, color, and material from messy vendor "
                    "spreadsheets and drafts readable product descriptions."
                ),
                automation_boundary=(
                    "Auto-fills standard attributes; merchandisers still review safety claims, "
                    "allergen labels, and regulated product specs."
                ),
                expected_benefit="Speeds up new product listings and improves search filters.",
            ),
            EcommerceUseCase(
                name="Return Eligibility Pre-Screening",
                workflow_area="Returns & Refunds",
                description=(
                    "Checks purchase dates, item categories, and customer photos against return "
                    "windows to generate return labels for straightforward requests."
                ),
                automation_boundary=(
                    "Low-cost standard returns clear automatically; expensive electronics or "
                    "flagged repeat-return accounts wait for a claims reviewer."
                ),
                expected_benefit="Gives customers faster refunds and lowers manual review queues.",
            ),
            EcommerceUseCase(
                name="Bounded Dynamic Pricing Suggestions",
                workflow_area="Pricing",
                description=(
                    "Tracks sell-through speed, stock levels, and competitor prices to suggest "
                    "markdowns or promo adjustments."
                ),
                automation_boundary=(
                    "Suggestions stay within strict margin floors and daily change caps; larger "
                    "cuts or flagship products require pricing manager sign-off."
                ),
                expected_benefit="Helps clear slow stock without accidentally eroding margins.",
            ),
            EcommerceUseCase(
                name="Pre-Checkout Fraud Signal Scoring",
                workflow_area="Trust & Safety",
                description=(
                    "Combines order velocity, shipping mismatches, and device signals to score "
                    "orders before warehouse fulfillment starts."
                ),
                automation_boundary=(
                    "Can trigger extra 3DS verification or a short manual hold; permanent account "
                    "bans remain strictly a human analyst decision."
                ),
                expected_benefit="Reduces chargebacks while avoiding false blocks on good buyers.",
            ),
        ],
        risks=[
            EcommerceRisk(
                risk_name="Unauthorized Discounts or Wrong Refund Promises",
                category="financial",
                impact_severity="high",
                impact_description=(
                    "An unguarded chat agent might invent coupon codes or promise full refunds "
                    "outside company policy, creating direct revenue loss."
                ),
                mitigation_strategy=(
                    "Enforce refund limits and discount rules in backend code so the LLM cannot "
                    "trigger payouts directly."
                ),
            ),
            EcommerceRisk(
                risk_name="Prompt Injection in Tickets or Product Reviews",
                category="security",
                impact_severity="high",
                impact_description=(
                    "Users or third-party sellers can hide instructions inside messages or product "
                    "descriptions to trick the model into leaking internal rules or abusing tools."
                ),
                mitigation_strategy=(
                    "Separate system instructions from delimited user data, restrict tool permissions, "
                    "and validate outputs against strict JSON schemas."
                ),
            ),
            EcommerceRisk(
                risk_name="Frustrating Bot Loops for Upset Customers",
                category="customer_trust",
                impact_severity="medium",
                impact_description=(
                    "Repeating scripted answers when an order is lost or late damages customer "
                    "trust and increases churn."
                ),
                mitigation_strategy=(
                    "Always show an easy button to reach a human agent and auto-escalate angry or "
                    "repeat tickets."
                ),
            ),
            EcommerceRisk(
                risk_name="Runaway Pricing Drops",
                category="operational",
                impact_severity="high",
                impact_description=(
                    "Bad competitor scrapes or buggy stock feeds can push automated pricing models "
                    "to underprice items drastically."
                ),
                mitigation_strategy=(
                    "Set hard minimum prices, cap daily percentage drops, and pause automation "
                    "automatically if order volume spikes abnormally."
                ),
            ),
            EcommerceRisk(
                risk_name="Customer PII Leakage and Consumer-Law Gaps",
                category="compliance",
                impact_severity="medium",
                impact_description=(
                    "Sending raw addresses or payment details into prompts, or giving wrong local "
                    "warranty info, creates GDPR/CCPA and regulatory exposure."
                ),
                mitigation_strategy=(
                    "Mask PII before calling the model, enforce short log retention, and pull legal "
                    "disclosures from region-specific templates."
                ),
            ),
        ],
        human_approval_mechanisms=[
            HumanApprovalMechanism(
                mechanism_name="Dollar and Margin Threshold Gate",
                trigger_condition=(
                    "Any refund over $50 or any proposed price change exceeding 10% of current SKU price."
                ),
                approver_role="Support Team Lead or Pricing Manager",
                fallback_behavior=(
                    "Hold the action in an approval queue and tell the customer a specialist is reviewing it."
                ),
            ),
            HumanApprovalMechanism(
                mechanism_name="Low-Confidence and Escalation Gate",
                trigger_condition=(
                    "Low model confidence, conflicting order data, or customer requests mentioning disputes or legal action."
                ),
                approver_role="Senior Customer Support Specialist",
                fallback_behavior=(
                    "Stop automated replies immediately and hand the ticket summary to a live agent."
                ),
            ),
        ],
        real_world_example=RealWorldExample(
            organization_or_platform="Mid-to-Large Online Retail Support & Returns Desk",
            automated_workflow=(
                "AI handles 'Where is my order?' tickets, checks return eligibility on low-cost "
                "goods, and normalizes supplier catalog attributes."
            ),
            human_oversight_model=(
                "Backend rules cap automated credits, suspicious returns queue for manual inspection, "
                "and merchandisers sign off on regulated product descriptions."
            ),
            observed_outcome=(
                "Support teams clear routine backlogs much faster while financial leakage stays "
                "bounded by deterministic policy checks."
            ),
        ),
        final_recommendation=(
            "Yes, medium-criticality e-commerce tasks can be automated safely if AI is treated as "
            "a bounded helper rather than an unchecked decision-maker. Keep pricing floors, refund "
            "limits, and permission checks in deterministic code, validate all inputs and outputs, "
            "and require human sign-off on high-value or ambiguous cases."
        ),
    )


def run_ecommerce_chain(
    settings: Settings,
    *,
    user_context: Optional[str] = None,
    task_question: str = DEFAULT_TASK1_QUESTION,
    mock: bool = False,
    llm_override: Optional[Any] = None,
    chain_override: Optional[Runnable[dict[str, Any], Any]] = None,
) -> ChainExecutionResult[EcommerceAutomationAnalysis]:
    """Execute Task 1 (E-Commerce Automation) via LCEL or explicit mock mode."""
    return execute_structured_task(
        task_id=1,
        task_name="ecommerce_automation",
        task_question=task_question,
        prompt=build_task1_prompt(),
        schema_cls=EcommerceAutomationAnalysis,
        mock_factory=build_mock_ecommerce_analysis,
        settings=settings,
        user_context=user_context,
        mock=mock,
        llm_override=llm_override,
        chain_override=chain_override,
    )
