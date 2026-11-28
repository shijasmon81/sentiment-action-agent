import json

from sentiment_action.classifier import Sentiment
from sentiment_action.data import clean_text
from sentiment_action.executor import Executor
from sentiment_action.pipeline import run, summarize
from sentiment_action.policy import Decision, PolicyConfig, review_plan
from sentiment_action.schemas import ActionPlan, ActionType, ProposedAction


def action(type_, **kw):
    base = dict(type=ActionType(type_), team="support", summary="s", rationale="r")
    return ProposedAction(**{**base, **kw})


def plan(*actions, confidence=0.9):
    return ActionPlan(language="english", category="delivery", severity="high", summary_en="x",
                      customer_impact="y", actions=list(actions), confidence=confidence)


def decisions(p, sentiment_conf=0.95, cfg=None):
    return [r.decision for r in review_plan(p, sentiment_conf, cfg)]


# ---------- policy ----------
def test_internal_actions_run_automatically():
    p = plan(action("create_ticket"), action("notify_team"), action("draft_reply", reply_text="Sorry"))
    assert decisions(p) == [Decision.auto] * 3


def test_customer_facing_and_money_need_approval():
    p = plan(action("send_reply", reply_text="Hi"), action("issue_refund", refund_amount=100))
    assert decisions(p) == [Decision.needs_approval, Decision.needs_approval]


def test_refund_over_limit_is_blocked():
    p = plan(action("issue_refund", refund_amount=5000))
    [review] = review_plan(p, 0.95)
    assert review.decision is Decision.blocked
    assert "exceeds" in review.reasons[0]


def test_refund_without_amount_is_blocked():
    assert decisions(plan(action("issue_refund"))) == [Decision.blocked]


def test_empty_reply_is_blocked():
    assert decisions(plan(action("draft_reply", reply_text="  "))) == [Decision.blocked]


def test_low_confidence_downgrades_auto_to_approval():
    p = plan(action("create_ticket"), confidence=0.3)
    assert decisions(p) == [Decision.needs_approval]
    assert decisions(plan(action("create_ticket")), sentiment_conf=0.4) == [Decision.needs_approval]


def test_policy_limits_are_configurable():
    p = plan(action("issue_refund", refund_amount=800))
    assert decisions(p, cfg=PolicyConfig(max_refund=1000)) == [Decision.needs_approval]


# ---------- executor + pipeline ----------
class FakeClassifier:
    def __init__(self, labels):
        self.labels = labels

    def predict(self, texts):
        p_neg = {"positive": 0.05, "neutral": 0.3, "negative": 0.9}
        return [Sentiment(l, 0.9, {"negative": p_neg[l]}) for l in self.labels[: len(texts)]]


def test_pipeline_only_plans_negative_and_respects_approvals(tmp_path):
    items = [{"id": "a", "text": "great"}, {"id": "b", "text": "awful"}, {"id": "c", "text": "broken"}]
    calls = []

    def planner(text, label, conf):
        calls.append(text)
        if text == "broken":
            raise RuntimeError("model unavailable")
        return plan(action("create_ticket"), action("issue_refund", refund_amount=50),
                    action("issue_refund", refund_amount=9999))

    approvals = []

    def approver(item, p, review):
        approvals.append(review.action.refund_amount)
        return None  # reviewer rejects

    ex = Executor(tmp_path)
    outcomes = run(items, FakeClassifier(["positive", "negative", "negative"]), planner, ex, approver)

    assert calls == ["awful", "broken"]                 # positive feedback never reaches the LLM
    assert approvals == [50]                            # blocked refund is never even offered for approval
    assert outcomes[2].error == "model unavailable"     # one failure doesn't stop the batch

    outbox = [json.loads(l) for l in (tmp_path / "outbox.jsonl").read_text().splitlines()]
    audit = [json.loads(l) for l in (tmp_path / "audit_log.jsonl").read_text().splitlines()]
    assert [r["action"] for r in outbox] == ["create_ticket"]   # only the auto action executed
    assert [r["decision"] for r in audit] == ["auto", "needs_approval", "blocked"]

    s = summarize(outcomes)
    assert s["plans"] == 1 and s["planning_errors"] == 1 and s["actions_executed"] == 1
    assert s["routed_to_agent"] == 2


def test_uncertain_feedback_is_routed_by_negative_probability(tmp_path):
    routed = []
    run([{"id": "n", "text": "meh"}], FakeClassifier(["neutral"]),        # top label neutral, P(neg) = 0.3
        lambda text, *a: routed.append(text) or plan(action("create_ticket")),
        Executor(tmp_path), lambda *a: None)
    assert routed == ["meh"]


def test_approved_action_is_executed_and_attributed(tmp_path):
    ex = Executor(tmp_path)
    run([{"id": "x", "text": "bad"}], FakeClassifier(["negative"]),
        lambda *a: plan(action("send_reply", reply_text="We are sorry")), ex, lambda *a: "ops-lead")
    [rec] = [json.loads(l) for l in (tmp_path / "outbox.jsonl").read_text().splitlines()]
    assert rec["approved_by"] == "ops-lead" and rec["reply_text"] == "We are sorry"


# ---------- data ----------
def test_clean_text_decodes_escapes():
    assert clean_text(r"I’m here, ok  ") == "I’m here, ok"
