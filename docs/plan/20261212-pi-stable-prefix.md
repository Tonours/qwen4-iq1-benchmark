# Implemented: opt-in reuse of stable Pi handoff prefixes

## Metadata
- Archived: 2026-12-12
- Source plan: `PLAN.md` — reduce repeated prefill at unchanged Qwen4 reasoning settings
- Source plan SHA-256: `c2aa5d2e757f268f6f649e52eabf5f9ada9d889ab923c77b99da7d779a70a7fb`
- Status: IMPLEMENTED
- Tier: standard; review: single
- Commit / branch: 9e122d6ae59391482fa0206e2d6d72b0f4914ca8 on perf/pi-stable-prefix
- Workflow initiative: pi-stable-prefix

## Outcome
The optional Pi example moves two volatile fields in a recognized outgoing handoff. No automatic activation, server configuration change or edit to historical results.

## Context
- The size and session ID changed before common rules and project definitions. A cache can reuse only a matching prefix with a restorable state.
- Moving metadata can change generated answers. Cache hits, raw throughput and quality require separate measurements.

## Decisions
### Transform only complete, consistent handoffs
- Context: Pi calls the provider payload hook on subsequent turns as well as startup.
- Choice: check provider, model, first user role, known markers, JSON shapes and session agreement. Copy only the affected message path. Keep other fields, tool order, sampling and cache namespaces.
- Rejected options: rewriting transcripts, dropping content, guessing missing identity or activating globally.
- Rationale: unrelated requests and ambiguous handoffs must pass through unchanged.
- Consequences: split or omitted state may prevent reuse. A launch without the extension restores normal behavior.

### Keep the experiment opt-in
- Context: eight matched synthetic pairs after two warmups, low thinking, four tools, temperature zero, 6.9K input tokens. A separate replay carried actual assistant replies into turn two.
- Choice: retain the original serving policy. On replay, median startup time to first token fell from 13.42 to 4.65 seconds. Both arms solved eight follow-ups. Exact startup replies fell from four to one. The deviations were case or punctuation in that replay. Memory headroom also missed the target.
- Rejected options: accept normalized replies as exact or promote a smaller PLE cache. Halving PLE gave less than a one-percent change in each measured engine rate.
- Rationale: the goal includes instruction following and unchanged reasoning quality. A single long pair or short synthetic tasks cannot establish general equivalence.
- Consequences: no production speedup claimed. The cold benchmark remains independent of the experiment.

## Accepted Drift
- Original plan/spec: paired medium and long trials, paired engine measurements and a guarded rollout decision.
- Implemented reality: added a long pair respecting producer section limits, replayed actual assistant history, and added two assertions after targeted mutation tests.
- Why accepted: one stress input exceeded the ordinary state section limit. Fixed assistant history alone could hide downstream effects of changed output.

## Validation Evidence
- Node 24 and 26 passed four tests with `node --test examples/pi/qwen-prefix.test.mjs`. The standard mutation probe could not run without the macOS write sandbox on Linux. Thirteen targeted mutations were detected on both platforms. Strict TypeScript checks passed, including against Pi 1.9.1 on macOS.
- An isolated Pi 1.9.1 request preserved the system message, low effort and four tools. Six sampled handoffs were reversible in memory. No private sessions were copied into the repository.
- pytest passed 28 tests. Ruff and diff checks passed. CLI validation covered 86 historical runs and the report matched. The smaller cache candidate retained 20/20 on the low-thinking suite. The original service was restored and checked.
- Simplify clean. Code quality checked against sibling Pi extensions. Independent Logic and parent Spec, no separate adversary required. Both fresh claude-opus-5-5 reviews returned GO with complete deciding-code evidence. Base dea6818a7df803b7daa3c8b9f3a0a95e7f445129. T1 full patch 92651fa99a52a48fb4ffd03db5c662253d4e4d2257ed0028ee89add32846622d. D1 cumulative patch a579f2bd3c8fdd55e42379cb4e2c49d9928bc1f4ab1fcb28d000f825fdcf29a0 verified both additional assertions.

## Follow-up State
- Maintain the original client until exact startup behavior, representative longer tasks and memory headroom all meet the deployment criteria.
- The example is provider-specific. Recheck handoff shape and provider hooks when their upstream versions change.
