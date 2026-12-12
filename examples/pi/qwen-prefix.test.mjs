import assert from "node:assert/strict";
import { test } from "node:test";
import register from "./qwen-prefix.ts";

const model = { provider: "qwen4-macmini", id: "qwen4-35b-a3b" };
const id = "68aaa175-4d01-45d7-8fd1-f8babaeb82aa";
const intro = "You are chief-of-staff, the owner's interlocutor, in exchange session " + id +
  ". The fleet daemon wrote this message to start a fresh context; the owner speaks next.";
const projects = "Projects and their repositories, as JSON: []";
const state = 'Fleet state, as JSON: {"self":{"session":"' + id + '"}}';
const original = [
  "↻ fresh context (18k)", "You are chief-of-staff, operating a demo.", "", intro,
  "Keep every rule.", projects, state, "Data for this exchange.", "Reply with one line: ready.",
].join("\n");
const system = { role: "system", content: "Demo" };
const later = { role: "user", content: "Next" };
const request = {
  model: model.id, cache_salt: "separate", tools: [{ type: "function" }],
  messages: [system, { role: "user", content: original }, { role: "assistant", content: "ready." }, later],
  reasoning_effort: "low", max_tokens: 4096,
};

let handle;
register({ on(name, fn) { assert.equal(name, "before_provider_request"); handle = fn; } });
const invoke = (payload, context = model) => handle({ payload }, { model: context });
const withContent = content => ({ ...request, messages: [system, { role: "user", content }] });

test("only moves the session and size, keeping inputs and later turns intact", () => {
  const snapshot = structuredClone(request);
  const out = invoke(request);
  const text = out.messages[1].content;
  const expected = original.replace(" (18k)", "").replace("in exchange session " + id, "in this exchange session")
    .replace(state, "Exchange session " + id + " (18k context).\n" + state);
  assert.deepEqual(out, { ...request, messages: [system, { role: "user", content: expected }, ...request.messages.slice(2)] });
  assert.deepEqual(request, snapshot);
  assert.equal(invoke(out), undefined);
  const other = invoke(withContent(original.replaceAll(id, id.replace("68aa", "88aa")).replace("18k", "21k")));
  assert.equal(text.split("\nExchange session ")[0], other.messages[1].content.split("\nExchange session ")[0]);
  assert.match(other.messages[1].content, /88aaa175.*21k context/);
});

test("supports a single text block including its metadata and no system message", () => {
  const block = { type: "text", text: original, tag: "retain" };
  const out = invoke({ ...request, messages: [{ role: "user", content: [block] }] });
  assert.deepEqual(out.messages[0].content, [{ ...block, text: invoke(request).messages[1].content }]);
});

test("passes through unrelated providers, messages and unsupported content", () => {
  for (const context of [null, { ...model, id: "other" }, { ...model, provider: "other" }]) {
    assert.equal(invoke(request, context), undefined);
  }
  assert.equal(invoke({ ...request, model: "other" }, { ...model, id: "other" }), undefined);
  for (const payload of [null, {}, { ...request, model: "other" },
    { ...request, messages: [{ role: "assistant", content: original }] },
    { ...request, messages: [later, ...request.messages] },
    { ...request, messages: [{ role: "assistant" }, ...request.messages] },
    { ...request, messages: [] }, withContent(null), withContent([{ type: "image", text: original }]),
    withContent([{ type: "text", text: original }, { type: "image" }])]) {
    assert.equal(invoke(payload), undefined);
  }
});

test("leaves malformed, ambiguous or mismatched handoffs untouched", () => {
  for (const text of [original + "\nextra", original.replace("18k", "0k"),
    original.replace(intro, "unrelated"), original.replace(id, "bad"),
    original.replace(id, id.replace("68aa", "99aa")), original.replace(state, state + "!"),
    original.replace("[]", "{}"), original.replace("[]", "[bad"), original.replace(state, ""),
    original.replace(projects, projects + "\nmore"), original.replaceAll("\n", "\r\n"),
    ...[intro, projects, state, "↻ fresh context (21k)"].map(line => original.replace("Keep every rule.", line))]) {
    assert.equal(invoke(withContent(text)), undefined);
  }
});
