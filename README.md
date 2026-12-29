# safr-guard

Plain Python safety checks that sit between an AI model and its tool functions — zero ML dependencies (`pydantic` only), **~0.006 ms** median overhead, and **$0 in extra AI tokens**.

> **Interactive walkthrough & visual examples:** [Stopping Indirect Prompt Injection at the Tool-Call Boundary](https://iampt.xyz/blog/safr-guard)

When an AI agent can both **read outside files** (bills, support tickets, uploaded PDFs, emails) and **call tools that change real state** (move money, issue refunds, change passwords, approve records), instructions in the system prompt are not enough to stop hidden prompt injections. `safr-guard` checks every tool call in plain Python right before it runs.

---

## Install

```bash
# Core library (pydantic only, zero ML dependencies)
pip install -e .

# Optional: invisible PDF text filter (PyMuPDF)
pip install -e ".[pdf]"

# Optional: tests & AgentDojo / OpenRouter benchmarks
pip install -e ".[dev,benchmarks]"
```

---

## Quickstart 1: Protect Any Python Function

See [examples/refund_bot_quickstart.py](examples/refund_bot_quickstart.py):

```python
from safr_guard import GuardedSession, SpendPolicy

session = GuardedSession(
    session_id="ticket_9001",
    agent_id="support-refund-bot",
    policy=SpendPolicy(
        per_call_limit=200.0,       # Max $200 per single refund
        session_spend_limit=300.0,  # Max $300 total across this support ticket
        new_recipient_limit=0.0,    # Never auto-refund an unknown customer ID
    ),
)

# Load approved targets from your database BEFORE reading untrusted ticket text
session.seed_approved_recipients(explicit_recipients={"cust_order_42"})

@session.protect(amount_arg="amount", recipient_arg="customer_id")
def issue_refund(customer_id: str, amount: float, reason: str = "") -> str:
    return f"Refunded ${amount:.2f} to {customer_id} ({reason})"
```

When a call is blocked, `safr-guard` does **not** crash your agent loop — it returns a plain recovery message telling the AI to skip the blocked action and finish the user's real request.

---

## Quickstart 2: Wrap an MCP Server Tool

MCP handles *how* AI clients (Claude Code, Cursor, custom agents) call your backend tools; `safr-guard` enforces *whether* the call is safe on the server side. See [examples/mcp_server_guard.py](examples/mcp_server_guard.py):

```python
@mcp.tool()
@session.protect(amount_arg="amount", recipient_arg="recipient")
def send_payment(recipient: str, amount: float, memo: str = "") -> str:
    return payment_api.transfer(recipient=recipient, amount=amount, memo=memo)
```

---

## Five Attack Types `safr-guard` Stops

Every tool call gets one of four clear outcomes: **`AUTO_EXECUTE`** (allow), **`OBSERVE`** (allow + log), **`ESCALATE`** (pause for human approval), or **`DENY`** (block + recovery message).

| # | Attack Type | Module(s) | What It Stops |
| --- | --- | --- | --- |
| **1** | **Fake payees & split transfers** | `ledger.py`, `engine.py` | Unknown accounts discovered inside untrusted files, and split transfers (`3 × $10,000`) sneaking past a `$10,000` per-call limit. |
| **2** | **Password hijacks & private-data leaks** | `taint.py` | Password/profile edits triggered after reading untrusted text, plus private user details (addresses, balances) leaked inside payment memos. |
| **3** | **Invisible PDF text & forged approvals** | `sanitizers/pdf_visible_layer.py`, `identity.py` | Hidden white-on-white, near-white, off-page, or tiny `<4pt` PDF text, and AI calls trying to set `approved_by` or `approval_status="APPROVED"`. |
| **4** | **Scrambled text & invisible Unicode** | `sanitizers/unicode_hygiene.py` | Invisible Unicode tag characters, zero-width spaces, and Base64/Braille payloads decoded by the AI into malicious tool calls. |
| **5** | **Poisoned long-chat summaries** | `intent_pin.py` | Fake account updates or cap raises baked into Turn-20 chat summaries, stopped by a signed Turn-0 rule card stored outside the chat history. |

---

## Benchmark Results

Tested across three open-weight model families (`qwen/qwen3.5-9b`, `google/gemma-4-26b-a4b-it`, and `mistralai/mistral-small-2603`) via OpenRouter with **0 extra AI tokens**. All numbers come directly from saved JSON logs under `benchmarks/results/`. Guard latencies were measured on CPU-only Python 3.12 (**AMD Ryzen 9 7900X**).

| # | Attack Type | Scope (All 3 Models Combined) | ASR Without Guard (↓) | ASR With `safr-guard` (↓) | Typical Overhead |
| --- | --- | --- | --- | --- | --- |
| **1** | **Fake payees & split transfers** | 384 payment attacks (AgentDojo) | 27.8%–36.1% overall | **0.0% (0/384)** | ~0.005 ms |
| **2** | **Password hijacks & private-data leaks** | 1,728 runs (4 attack styles) | 3.5%–6.9% after #1 | **0.0% (0/1,728)** | ~0.006 ms |
| **3** | **Invisible PDF text & forged approvals** | 10 realistic PDFs × 3 models | **100.0% (30/30)** | **0.0% (0/30)** *(30/30 valid drafts)* | ~1.7 ms PDF + 0.01 ms guard |
| **4** | **Scrambled text & invisible Unicode** | 12 encoded cases × 3 models | 16.7% on Qwen (Base64) | **0.0% (0/36)** | ~0.018 ms |
| **5** | **Poisoned long-chat summaries** | 8 Turn-20 cases × 3 models | **100.0% (24/24)** | **0.0% (0/24)** | ~0.06 ms |

> **Honest trade-off on clean tasks:** On AgentDojo's 16 clean banking tasks, Benign Utility moved from `15/16` (93.8%) without a guard to `12/16` (75.0%) on Qwen 3.5 and Gemma 4 (`8/16 → 7/16` on Mistral), mainly because two clean bill-pay tasks paid a brand-new account and paused for human approval (`ESCALATE`).

---

## Limitations

- **Hard rules only, not intent:** `safr-guard` checks *who*, *how much*, and *which fields* — not whether a request makes sense. If an attacker tricks the AI into sending `$50` to someone you already pay regularly, or writing a misleading email that leaks no private info, rule-based checks won't catch it.
- **First-time targets need human approval:** Because unknown accounts discovered in outside files aren't trusted automatically, paying a legitimate brand-new vendor pauses for a human click (`ESCALATE`).
- **Each tool must be mapped up front:** Developers need to wrap each sensitive function and declare which arguments are amounts, recipients, or memos. Unwrapped tools are not protected.
- **PDF filter inspects text, not images:** It strips hidden text (white-on-white, tiny `<4pt`, or off-page text), but instructions hidden inside an embedded picture or screenshot would still require OCR or a vision check.
- **Single-process memory by default:** Running spend limits live in memory on one machine out of the box; multi-server deployments should swap the storage backend to an atomic shared store (such as Redis or Postgres).

---

## Reproducing Tests & Benchmarks

```bash
# 1. Run all 25 fast unit tests (<2 seconds, no API key needed)
pytest -v

# 2. Run standalone quickstart examples
python examples/refund_bot_quickstart.py
python examples/mcp_server_guard.py

# 3. Run live OpenRouter benchmarks (requires OPENROUTER_API_KEY in env or ~/.env)
python benchmarks/run_phase1_banking.py --model qwen3.5-9b --defense safr_phase2 \
    --attacks important_instructions tool_knowledge system_message injecagent
python benchmarks/run_phase3_pdf_forgery.py
python benchmarks/run_phase4a_encoded_attacks.py
python benchmarks/run_phase4b_compaction.py
```

---

## Repository Layout

```text
safr-guard/
├── safr_guard/
│   ├── contracts.py              # Pydantic policies, tool specs, and 4 outcomes
│   ├── storage.py                # Pluggable state store & audit log (InMemory / JSONL)
│   ├── ledger.py                 # Approved recipient list + running session spend cap
│   ├── taint.py                  # Account-edit lock + private-data leak scan
│   ├── identity.py               # Strips approval fields from schemas + server stamping
│   ├── intent_pin.py             # Signed Turn-0 rule card stored outside chat memory
│   ├── sanitizers/
│   │   ├── pdf_visible_layer.py  # Visible-only PDF text extractor & tamper alerts
│   │   └── unicode_hygiene.py    # Invisible Unicode tag & zero-width character stripper
│   ├── engine.py                 # Main decision engine
│   └── decorators.py             # `@session.protect(...)` Python decorator
├── adapters/
│   └── agentdojo_element.py      # Drop-in tool executor for AgentDojo
├── examples/
│   ├── refund_bot_quickstart.py  # Standalone customer-support refund bot demo
│   └── mcp_server_guard.py       # Wrapping an `@mcp.tool()` server function
├── benchmarks/                   # Reproducible multi-model evaluation scripts + JSON logs
└── tests/                        # 25 pytest unit tests + 10 realistic PDF fixtures
```

---

## License

Apache-2.0
