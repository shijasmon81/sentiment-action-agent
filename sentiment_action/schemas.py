"""Structured output the LLM must return for each piece of negative feedback."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class IssueCategory(str, Enum):
    product_quality = "product_quality"
    delivery = "delivery"
    billing = "billing"
    customer_service = "customer_service"
    app_or_website = "app_or_website"
    pricing = "pricing"
    other = "other"


class ActionType(str, Enum):
    create_ticket = "create_ticket"           # internal: log the issue for the owning team
    notify_team = "notify_team"               # internal: alert a team channel
    draft_reply = "draft_reply"               # customer-facing text, saved as a draft
    send_reply = "send_reply"                 # customer-facing, sent immediately
    issue_refund = "issue_refund"             # money leaves the business
    escalate_to_manager = "escalate_to_manager"


class ProposedAction(BaseModel):
    type: ActionType
    team: Literal["support", "logistics", "finance", "product", "engineering", "management"]
    summary: str = Field(description="One sentence: what this action does")
    reply_text: str | None = Field(None, description="Customer reply, in the customer's language")
    refund_amount: float | None = Field(None, description="Refund in SAR, only for issue_refund")
    rationale: str = Field(description="Why this action is justified by the feedback")


class ActionPlan(BaseModel):
    language: Literal["english", "arabic"]
    category: IssueCategory
    severity: Literal["low", "medium", "high", "critical"]
    summary_en: str = Field(description="One-sentence English summary of the complaint")
    customer_impact: str
    actions: list[ProposedAction] = Field(description="1-4 actions, most important first")
    confidence: float = Field(description="0-1: how sure you are the plan fits the feedback")
