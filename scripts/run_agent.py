"""Run the full pipeline over a feedback file.

Usage:
    AWS_PROFILE=default python scripts/run_agent.py data/sample_feedback.jsonl            # ask before each risky action
    AWS_PROFILE=default python scripts/run_agent.py data/sample_feedback.jsonl --reject   # non-interactive: reject all
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from sentiment_action.classifier import SentimentClassifier
from sentiment_action.executor import Executor
from sentiment_action.pipeline import run, summarize
from sentiment_action.planner import make_client, plan_actions

ROOT = Path(__file__).resolve().parents[1]


def interactive_approver(item, plan, review):
    a = review.action
    print(f"\n--- Approval needed for {item['id']} ---")
    print(f"Feedback : {item['text']}")
    print(f"Action   : {a.type.value} -> {a.team}: {a.summary}")
    if a.refund_amount:
        print(f"Refund   : {a.refund_amount:.0f} SAR")
    if a.reply_text:
        print(f"Reply    : {a.reply_text}")
    print(f"Why      : {'; '.join(review.reasons)}")
    answer = input("Approve? [y/N] ").strip().lower()
    return "cli-reviewer" if answer == "y" else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("feedback_file")
    parser.add_argument("--reject", action="store_true", help="reject every action that needs approval")
    args = parser.parse_args()

    items = [json.loads(l) for l in Path(args.feedback_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    run_dir = ROOT / "runs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    client = make_client()

    outcomes = run(
        items,
        classifier=SentimentClassifier(ROOT / "models" / "sentiment"),
        planner=lambda text, label, conf: plan_actions(client, text, label, conf),
        executor=Executor(run_dir),
        approver=(lambda *a: None) if args.reject else interactive_approver,
    )

    plans = [
        {"id": o.feedback["id"], "text": o.feedback["text"], "sentiment": o.sentiment,
         "sentiment_confidence": round(o.sentiment_confidence, 3), "p_negative": round(o.p_negative, 3),
         "plan": o.plan.model_dump(mode="json") if o.plan else None, "error": o.error}
        for o in outcomes
    ]
    (run_dir / "plans.json").write_text(json.dumps(plans, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = summarize(outcomes)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {run_dir.relative_to(ROOT)}/ (plans.json, outbox.jsonl, audit_log.jsonl, summary.json)")


if __name__ == "__main__":
    main()
