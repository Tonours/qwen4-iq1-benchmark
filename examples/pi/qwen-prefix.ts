import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const title = /^↻ fresh context \(([1-9]\d*k)\)$/u;
const intro = /^You are chief-of-staff, the owner's interlocutor, in exchange session ([\da-f]{8}-(?:[\da-f]{4}-){3}[\da-f]{12})\. The fleet daemon wrote this message to start a fresh context; the owner speaks next\.$/u;
const projects = "Projects and their repositories, as JSON: ";
const state = "Fleet state, as JSON: ";

function record(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseLine(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return undefined;
  }
}

// Keep the role and rules in place. Move the two volatile values to the
// boundary between project definitions and per-session state.
function stableHandoff(text: string): string | undefined {
  if (!text.startsWith("↻ fresh context (") || text.includes("\r")) return;
  const lines = text.split("\n");
  const size = title.exec(lines[0] ?? "")?.[1];
  if (!size || lines.at(-1) !== "Reply with one line: ready.") return;

  const start = lines.findIndex(line => intro.test(line));
  const project = lines.findIndex(line => line.startsWith(projects));
  const stateLine = lines[project + 1];
  if (start < 2 || project <= start || !stateLine?.startsWith(state)) return;
  const markers = lines.filter(line =>
    line.startsWith("↻ fresh context") || intro.test(line) ||
    line.startsWith(projects) || line.startsWith(state)
  );
  if (markers.length !== 4) return;

  const session = intro.exec(lines[start]!)![1]!;
  const data = parseLine(stateLine.slice(state.length));
  if (!record(data) || !record(data.self) || data.self.session !== session) return;
  if (!Array.isArray(parseLine(lines[project]!.slice(projects.length)))) return;

  lines[0] = "↻ fresh context";
  lines[start] = lines[start]!.replace("in exchange session " + session + ".", "in this exchange session.");
  lines.splice(project + 1, 0, "Exchange session " + session + " (" + size + " context).");
  return lines.join("\n");
}

export default function qwenPrefix(pi: ExtensionAPI): void {
  pi.on("before_provider_request", ({ payload }, { model }) => {
    if (model?.provider !== "qwen4-macmini" || model.id !== "qwen4-35b-a3b") return;
    if (!record(payload) || payload.model !== model.id || !Array.isArray(payload.messages)) return;
    const messages: unknown[] = payload.messages;
    const index = messages.findIndex(m => !record(m) || m.role !== "system");
    const user = messages[index];
    if (!record(user) || user.role !== "user") return;

    const content = user.content;
    const block: unknown = Array.isArray(content) && content.length === 1 ? content[0] : undefined;
    const text = record(block) && block.type === "text" ? block.text : content;
    if (typeof text !== "string") return;
    const next = stableHandoff(text);
    if (!next) return;
    const copy = messages.slice();
    copy[index] = { ...user, content: record(block) ? [{ ...block, text: next }] : next };
    return { ...payload, messages: copy };
  });
}
