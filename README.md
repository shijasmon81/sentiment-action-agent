# Sentiment → Action Agent (Arabic + English)

Turns customer feedback into **responsible business action**. A fine-tuned multilingual sentiment model triages incoming messages. Claude (via the Claude API or Amazon Bedrock) turns each likely complaint into a structured action plan. A deterministic policy engine decides which actions run automatically, which wait for a person, and which are blocked. Every decision is written to an audit log.

```
feedback ──► sentiment model ──► P(negative) ≥ 0.25? ──► Claude planner ──► policy engine ──► executor
 (AR / EN)    (fine-tuned           no → stop               structured         auto ─────────► outbox
              MiniLM, local)                                ActionPlan         needs approval ► human ─► outbox
                                                                               blocked ───────► audit log only
```

## Why this design

- **The model proposes, code decides.** The LLM never executes anything. Refunds and customer-facing sends always need human approval, refunds above 500 SAR are blocked outright, and low-confidence plans lose their automatic actions. These rules live in `policy.py` as plain Python, so they can be reviewed and tested.
- **A cheap local model triages first.** Only likely complaints reach the LLM, which keeps cost and latency down.
- **Structured output, not free text.** Claude returns a validated `ActionPlan` (Pydantic): category, severity, an English summary, and 1–4 typed actions, with any reply written in the customer's language.
- **Prompt-injection resistant.** Feedback is passed as data. Even if a message talks the model into proposing a 5,000 SAR refund, the policy engine blocks it.

## Sentiment model results

`paraphrase-multilingual-MiniLM-L12-v2` fine-tuned on Arabic and English tweets from the `multilingual-sentiments` dataset (positive / neutral / negative; 1,839 training tweets per language). Scores are on the held-out test sets (870 per language):

| Macro-F1 | TF-IDF + logistic regression | Fine-tuned MiniLM |
|---|---:|---:|
| English | 0.53 | **0.70** |
| Arabic | 0.46 | **0.60** |
| Negative-class F1 (EN / AR) | 0.60 / 0.56 | **0.75 / 0.62** |

### Finding: tweets ≠ customer complaints

On the 16 synthetic customer messages in `data/sample_feedback.jsonl`, the model's top label missed several clear complaints. A double charge and a no-show came out *neutral*, and "prices went up 40%" came out *positive*. That's the domain shift from tweets to service feedback. Two changes in response:

1. **Route on P(negative), not on the top label.** Any message with P(negative) ≥ 0.25 goes to the planner, because a missed complaint costs more than an extra LLM call. That catches **8 of the 10 complaints** in the sample, and still leaves out the questions and the prompt-injection message.
2. **Still missed:** the sarcastic message (P(negative) = 0.17) and the price complaint (P(negative) = 0.02). The next step is fine-tuning on in-domain customer-service data (see below).

## Example run (real output)

`examples/sample_run/` is a real run on the 16 sample messages, using Claude Opus 5.5 with every approval rejected:

| Step | Result |
|---|---|
| Messages routed to the planner (P(negative) ≥ 0.25) | 8 of 16. Positives, questions and the prompt-injection message were never sent to the LLM |
| Valid structured plans | 8 of 8, no errors |
| Actions run automatically (tickets, team alerts, draft replies) | 22 |
| Actions held for human approval | 3: a 350 SAR refund (paid no-show), a 220 SAR refund (double charge), a manager escalation (agent hung up) |
| Actions blocked | 1: a refund Claude proposed without knowing the amount |

Replies are written in the customer's language and register. For example, to an Arabic complaint about a late technician who left a mess:

> أهلاً وسهلاً، نعتذر لك جداً عن تأخر الفني ساعتين بدون اعتذار، وعن تركه المكان غير نظيف بعد انتهاء الشغل… رفعنا ملاحظتك للمشرف المختص عشان يتابع الموضوع مع الفني.

**A design change prompted by the first live run:** the first version also held every action for approval when the *sentiment model* was unsure. That sent 11 routine tickets and drafts to a person, even though Claude had confirmed each complaint with 0.85–0.9 confidence. Now sentiment only decides routing, and the planner's own confidence decides whether actions run without a person.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

pytest                                      # 11 tests: policy rules, approvals, audit log, routing
python scripts/train_sentiment.py           # ~4 min on an M2; writes models/sentiment + results/
export ANTHROPIC_API_KEY=...        # Claude API (or put it in a git-ignored .env file), or instead:
# export AWS_PROFILE=<profile> AWS_REGION=us-east-2   # Claude on Amazon Bedrock
python scripts/run_agent.py data/sample_feedback.jsonl
```

The agent asks for approval in the terminal before every refund or customer-facing send. Each run writes `runs/<timestamp>/` containing `plans.json`, `outbox.jsonl` (what was executed), `audit_log.jsonl` (every decision with reasons) and `summary.json`.

**Requirements:** either an Anthropic API key (uses `claude-opus-5-5`, with server-side fallback if a request is declined), or AWS credentials with Bedrock access to `anthropic.claude-opus-5-5` (falls back client-side to `anthropic.claude-opus-4-8`). The provider is picked automatically; override it with `LLM_PROVIDER=anthropic|bedrock` and `PLANNER_MODEL`.

## Project layout

| File | Role |
|---|---|
| `sentiment_action/data.py` | Load and clean the Arabic and English data |
| `scripts/train_sentiment.py` | Fine-tune and compare against the TF-IDF baseline |
| `sentiment_action/classifier.py` | Inference with the fine-tuned model |
| `sentiment_action/schemas.py` | `ActionPlan` / `ProposedAction` structured output |
| `sentiment_action/planner.py` | Claude (API or Bedrock): feedback → `ActionPlan` |
| `sentiment_action/policy.py` | Auto / needs approval / blocked rules |
| `sentiment_action/executor.py` | Sandboxed execution: outbox + audit log |
| `sentiment_action/pipeline.py` | End-to-end flow and run summary |

## Next steps

- Fine-tune on labelled customer-service messages (Arabic dialects especially) to close the domain gap.
- Swap the sandbox executor for real integrations (ticketing, Slack, WhatsApp Business API, payments).
- Add an approval UI and a daily insights report (top issue categories, trends per branch).

## Tech

Python · Hugging Face Transformers · PyTorch (Apple MPS) · scikit-learn · Anthropic SDK (Claude API / Amazon Bedrock) · Pydantic · pytest
