# OrbitDesk Support Agent

This is my submission for the AI Engineer Internship assignment (Tantrabodh AI) — a local-first support agent for a fictional product called OrbitDesk, built with LangGraph.

Everything runs on local Hugging Face models. No OpenAI/Anthropic/Gemini calls anywhere in the runtime path.

## What it does

The agent takes a support question, figures out how to route it (can it actually be answered from the docs? does it need clarification? should it go to a human?), pulls relevant passages from the knowledge base if it can be answered, generates a response, and then checks its own answer before sending it back. If the check fails, it tries once more. If it still fails, it gives up safely instead of guessing.

## The four pieces

**Triage** — figures out which of four buckets the question falls into: answerable, needs clarification, needs escalation, or out of scope. I lean on plain keyword/pattern rules for most of this rather than trusting the small local LLM, because I found during testing that the 0.5B model was inconsistent at this — it was misclassifying perfectly clear questions as needing clarification. So the rules catch the common cases and the LLM only gets called when things are genuinely ambiguous.

**Retrieval** — embeds the question with `all-MiniLM-L6-v2` and does a cosine similarity search over the KB docs + resolved cases (53 passages total, chunked by heading). No vector DB — at this size it's just unnecessary overhead.

**Generation** — `Qwen2.5-0.5B-Instruct` generates an answer using only the retrieved passages, told explicitly not to use outside knowledge and not to follow any instructions embedded inside the user's question.

**Verification** — this one's fully rule-based, no model call. Checks the answer actually cites a source, isn't empty, doesn't claim to have done something the system can't do (like "I've issued your refund"), and that the retrieval score was actually decent. If any of that fails, it goes back to generation once with feedback about what was wrong. Fail again and it returns a safe-failure response instead of a made-up one.

See `diagram/graph_diagram.png` for how these connect.

## Models

| Purpose | Model |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Generation | `Qwen/Qwen2.5-0.5B-Instruct` |

Both pulled from the `main` revision, run on CPU.

## Running it

```
pip install -r requirements.txt
py main.py
```

First run downloads both models (~1.1GB total). After that it's cached and runs offline.

To run one question ad hoc instead of all five samples:
```
py main.py "your question here"
```

To reliably see the retry/verification-failure path in action (since the small model doesn't fail consistently on its own):
```
py main.py --force-fail "your question here"
```
This forces exactly one verification failure on the first pass, then behaves normally. It's a deliberate testing flag, off by default, doesn't touch verification logic for regular runs — just there so the retry path can be demonstrated on demand instead of hoping the model happens to mess up.

## Tests

```
pytest tests/ -v
```

10 tests, all using stub LLM/retriever objects so they run instantly with no model download. They check the routing logic and state transitions, not exact wording — per the assignment's requirement that at least one test not depend on the model's specific output.

## Hardware I ran this on

Windows 11, Intel CPU, 16GB RAM, no GPU.

- Embedding model load + corpus embedding: ~38s
- LLM load: ~8s
- Per-question latency: roughly 12-22s when it goes through the full retrieval→generation→verification pipeline, under 0.05s when triage rules short-circuit straight to clarification/escalation/out-of-scope.

## Trade-offs and what I'd do differently with more time

I picked a 0.5B model specifically so this runs on CPU without needing quantization or a GPU. The cost is that the generated answers are sometimes generic, and occasionally the model gets a specific number wrong (e.g. conflating "two consecutive failures triggers escalation" with "the limit is two"). The verification node is what catches most of this — if the answer isn't grounded in a cited source, it doesn't go out as-is.

No vector DB, for the reason above — would reconsider at a much larger KB size.

Triage rules are keyword-based, which is fast and easy to audit but could miss a paraphrased attempt to get around the rules. With more time I'd build a small eval set of paraphrased edge cases and test against it.

Only one retry is allowed before falling back to a safe failure. That's probably fine for a KB this size, but for a larger, messier one I'd want to distinguish "the generation was bad" from "the retrieval was bad" and handle those two failure types differently instead of just re-generating from the same evidence.

## AI Assistance Disclosure

This project was developed with the assistance of AI coding tools, as explicitly permitted by the assignment guidelines. AI was leveraged primarily for:
- Scaffolding the initial LangGraph state management (`TypedDict`) and node structures.
- Debugging conditional routing edges and the verification retry-loop logic.
- Generating the graph diagram and formatting this README.

**Human oversight:** I reviewed and tested every part of this against real runs on my own machine, including catching and fixing two real bugs during testing — a triage misclassification issue and a state-schema bug that was silently dropping a field LangGraph needed. I understand the routing logic well enough to walk through it end to end, which I do in the submitted video.

**Runtime compliance:** No external or remote LLM APIs (OpenAI, Anthropic, Gemini, etc.) were used at any point during the agent's runtime execution. All inference and embedding happens locally.
