"""End-to-end flow: classify -> plan (negative only) -> policy review -> approval -> execute."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from .executor import Executor
from .policy import Decision, PolicyConfig, Review, review_plan
from .schemas import ActionPlan

# Called for each action that needs a human; returns the approver's name, or None to reject
Approver = Callable[[dict, ActionPlan, Review], "str | None"]


@dataclass
class Outcome:
    feedback: dict
    sentiment: str
    sentiment_confidence: float
    p_negative: float
    plan: ActionPlan | None = None
    records: list[dict] = field(default_factory=list)
    error: str | None = None


def run(items: list[dict], classifier, planner: Callable, executor: Executor, approver: Approver,
        policy: PolicyConfig | None = None) -> list[Outcome]:
    policy = policy or PolicyConfig()
    sentiments = classifier.predict([i["text"] for i in items])
    outcomes = []
    for item, s in zip(items, sentiments):
        p_negative = s.scores.get("negative", 0.0)
        outcome = Outcome(item, s.label, s.confidence, p_negative)
        outcomes.append(outcome)
        # Route on P(negative), not the top label: a missed complaint costs more than an extra LLM call
        if p_negative < policy.route_threshold:
            continue
        try:
            outcome.plan = planner(item["text"], s.label, p_negative)
        except Exception as e:  # a failed plan must never stop the batch
            outcome.error = str(e)
            continue
        for review in review_plan(outcome.plan, p_negative, policy):
            approved_by = approver(item, outcome.plan, review) if review.decision is Decision.needs_approval else None
            outcome.records.append(executor.handle(item["id"], review, approved_by))
    return outcomes


def summarize(outcomes: list[Outcome]) -> dict:
    records = [r for o in outcomes for r in o.records]
    return {
        "feedback": len(outcomes),
        "sentiment": dict(Counter(o.sentiment for o in outcomes)),
        "routed_to_agent": sum(o.plan is not None or o.error is not None for o in outcomes),
        "plans": sum(o.plan is not None for o in outcomes),
        "planning_errors": sum(o.error is not None for o in outcomes),
        "categories": dict(Counter(o.plan.category.value for o in outcomes if o.plan)),
        "actions_by_decision": dict(Counter(r["decision"] for r in records)),
        "actions_executed": sum(r["executed"] for r in records),
    }
