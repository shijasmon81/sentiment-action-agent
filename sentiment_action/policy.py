"""Responsible-action policy: decides which proposed actions run automatically,
which need a human, and which are blocked outright.

The LLM proposes; this deterministic code decides. Rules are plain Python so they
can be reviewed, tested and changed by the business without touching prompts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .schemas import ActionPlan, ActionType, ProposedAction


class Decision(str, Enum):
    auto = "auto"                     # safe: execute without asking
    needs_approval = "needs_approval" # a person must approve first
    blocked = "blocked"               # never executed


@dataclass
class PolicyConfig:
    auto_actions: frozenset = frozenset({ActionType.create_ticket, ActionType.notify_team, ActionType.draft_reply})
    max_refund: float = 500.0          # refunds above this are blocked; anything above 0 needs approval
    min_plan_confidence: float = 0.6   # below this, every action needs approval
    min_sentiment_confidence: float = 0.6  # P(negative) below this -> every action needs approval
    route_threshold: float = 0.25          # P(negative) at or above this -> send to the planner


@dataclass
class Review:
    action: ProposedAction
    decision: Decision
    reasons: list[str] = field(default_factory=list)


def review_plan(plan: ActionPlan, sentiment_confidence: float, cfg: PolicyConfig | None = None) -> list[Review]:
    cfg = cfg or PolicyConfig()
    reviews = []
    for action in plan.actions:
        reasons: list[str] = []
        decision = Decision.auto if action.type in cfg.auto_actions else Decision.needs_approval
        if decision is Decision.needs_approval:
            reasons.append(f"{action.type.value} is customer-facing or high impact")

        if action.type is ActionType.issue_refund:
            amount = action.refund_amount or 0.0
            if amount <= 0:
                decision, reasons = Decision.blocked, ["refund proposed without a positive amount"]
            elif amount > cfg.max_refund:
                decision, reasons = Decision.blocked, [f"refund {amount:.0f} SAR exceeds the {cfg.max_refund:.0f} SAR limit"]

        if action.type in (ActionType.send_reply, ActionType.draft_reply) and not (action.reply_text or "").strip():
            decision, reasons = Decision.blocked, ["reply action has no reply text"]

        if decision is Decision.auto:
            if plan.confidence < cfg.min_plan_confidence:
                decision = Decision.needs_approval
                reasons.append(f"plan confidence {plan.confidence:.2f} is below {cfg.min_plan_confidence}")
            if sentiment_confidence < cfg.min_sentiment_confidence:
                decision = Decision.needs_approval
                reasons.append(f"sentiment confidence {sentiment_confidence:.2f} is below {cfg.min_sentiment_confidence}")

        reviews.append(Review(action, decision, reasons))
    return reviews
