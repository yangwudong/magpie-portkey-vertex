// Live check of the passthrough route against a real Portkey gateway: the
// sign-in's project/region lookup, model discovery, and for each model a
// streamed answer, a thinking tool call replayed with its signature, and
// (Claude) the prompt cache. Not part of `bun test`: it spends tokens and
// needs secrets.
//
// Reads, from the environment or from `.env` in the project root (bun loads
// it on its own; it is git-ignored and not published):
//   PORTKEY_BASE_URL   the gateway, ending in /v1
//   PORTKEY_API_KEY    the Portkey key
//   PORTKEY_PROVIDER   the Vertex provider slug, @your-vertex-provider
//   LIVE_MODELS        optional, comma-separated; default gemini-4-neon,anthropic.claude-opus-5-5
//   PORTKEY_CONTROL_PLANE_URL  optional, default https://api.portkey.ai/v1
//
// Run: bun scripts/live.ts. Nothing secret is printed: the gateway, key and
// GCP project are masked.
import { normalizeContext, type Api, type AssistantMessage, type Context, type Model } from "@earendil-works/pi-ai";
import { createPortkeyStream, DEFAULT_SWITCHES, discoverGatewayModels, lookupVertexRoute, normalizeBaseUrl, readConfig, toProviderModels, vertexBaseUrl } from "../index.ts";
import { familyOf } from "../src/convert.ts";

const need = (name: string) => {
  const value = process.env[name]?.trim();
  if (!value) {
    console.error(`${name} is not set: copy .env.example to .env and fill it in`);
    process.exit(2);
  }
  return value;
};
const base = normalizeBaseUrl(need("PORTKEY_BASE_URL"));
const apiKey = need("PORTKEY_API_KEY");
const provider = need("PORTKEY_PROVIDER");
const controlPlane = process.env.PORTKEY_CONTROL_PLANE_URL?.trim() || "https://api.portkey.ai/v1";
const ids = (process.env.LIVE_MODELS?.trim() || "gemini-4-neon,anthropic.claude-opus-5-5").split(",").map((s) => s.trim()).filter(Boolean);
const masked = apiKey.length > 8 ? `${apiKey.slice(0, 4)}…${apiKey.slice(-4)}` : "****";

let project = "";
const hide = (s: string) => {
  let out = s.split(base).join("<gateway>").split(apiKey).join("<key>");
  if (project) out = out.split(encodeURIComponent(project)).join("<project>").split(project).join("<project>");
  return out;
};
let failed = 0;
async function step(title: string, run: () => Promise<string>) {
  const started = Date.now();
  try {
    const said = await run();
    console.log(`✔ ${title} (${Date.now() - started}ms)\n  ${hide(said).replace(/\n/g, "\n  ")}\n`);
  } catch (error) {
    failed++;
    console.log(`✘ ${title}\n  ${hide(String((error as Error)?.message ?? error))}\n`);
  }
}

console.log(`gateway  <gateway>   provider ${provider}   key ${masked}\n`);

let location = "";
await step("the provider's project and region, from Portkey's control plane", async () => {
  const route = await lookupVertexRoute(controlPlane, provider, apiKey);
  if ("failed" in route) throw new Error(route.failed.join("; "));
  ({ project, location } = route);
  return `project <project> (${project.length} chars), region ${location}`;
});
if (!project) process.exit(1);
const env = { PORTKEY_BASE_URL: base, PORTKEY_PROVIDER: provider, VERTEX_PROJECT: project, VERTEX_LOCATION: location };

const config = readConfig(null);
let models = toProviderModels(config.models, config.headers);
await step("GET /models (the provider's Model Catalog)", async () => {
  models = await discoverGatewayModels(config, {
    credential: { type: "oauth", access: apiKey, env } as never, allowNetwork: true, signal: AbortSignal.timeout(30_000),
  });
  return `${models.length} chat models: ${models.map((m) => m.id).join(", ")}`;
});

const stream = createPortkeyStream(config.headers, { ...DEFAULT_SWITCHES, retry: 0 });
const sent: Array<{ url: string; status?: number; headers: Record<string, string> }> = [];
const fetchLogged: typeof fetch = async (url, init) => {
  const headers = Object.fromEntries(new Headers(init?.headers));
  if (headers["x-portkey-api-key"]) headers["x-portkey-api-key"] = masked;
  const entry: (typeof sent)[number] = { url: String(url), headers };
  sent.push(entry);
  const response = await fetch(url, init);
  entry.status = response.status;
  return response;
};

const summary = (m: AssistantMessage) => [
  `stop ${m.stopReason}; in ${m.usage.input} out ${m.usage.output} (reasoning ${m.usage.reasoning ?? "-"}) cacheRead ${m.usage.cacheRead} cacheWrite ${m.usage.cacheWrite}`,
  ...m.content.map((c) =>
    c.type === "text" ? `text: ${c.text.slice(0, 120)}${c.textSignature ? "  [signed]" : ""}`
      : c.type === "thinking" ? `thinking: ${c.thinking.slice(0, 80).replace(/\n/g, " ")}…${c.thinkingSignature ? "  [signed]" : ""}`
        : `toolCall ${c.name}(${JSON.stringify(c.arguments)})${c.thoughtSignature ? "  [signed]" : ""}`),
].join("\n");
const tools = [{ name: "get_time", description: "Current time in a city", parameters: { type: "object", properties: { city: { type: "string" } }, required: ["city"] } }];
// Over every family's cache minimum, and the same on every call.
const longSystem = "Use tools when asked.\n" + Array.from({ length: 300 }, (_, i) => `Rule ${i + 1}: on topic ${i + 1}, answer briefly and cite rule ${i + 1}.`).join("\n");

for (const id of ids) {
  const entry = models.find((m) => m.id === id) ?? toProviderModels([{ id }], {})[0];
  const model = { ...entry, provider: "portkey-vertex", api: "portkey-vertex-ai-sdk", baseUrl: "x" } as unknown as Model<Api>;
  const family = familyOf(id);
  console.log(`=== ${id}: ${hide(vertexBaseUrl(base, project, location, family))}/…\n`);
  const ask = async (context: Context, reasoning?: "low" | "high") => {
    const message = await stream(model, normalizeContext(context), { apiKey, env, reasoning, fetch: fetchLogged }).result();
    if (message.stopReason === "error" || message.stopReason === "aborted") throw new Error(message.errorMessage ?? message.stopReason);
    return message;
  };
  await step(`${id}: plain streamed answer`, async () => summary(await ask({
    systemPrompt: "Answer in one short sentence.",
    messages: [{ role: "user", content: "Say hello and name the model you are.", timestamp: 0 }],
  })));
  await step(`${id}: thinking + tool call, then replay with its signature`, async () => {
    const user = { role: "user" as const, content: "What time is it in Paris? Use the tool.", timestamp: 0 };
    const first = await ask({ systemPrompt: longSystem, messages: [user], tools }, "high");
    const call = first.content.find((c) => c.type === "toolCall");
    if (!call || call.type !== "toolCall") return `${summary(first)}\n(no tool call, nothing to replay)`;
    const second = await ask({
      systemPrompt: longSystem, tools,
      messages: [user, first, { role: "toolResult", toolCallId: call.id, toolName: call.name, content: [{ type: "text", text: "14:05" }], isError: false, timestamp: 1 }],
    }, "high");
    return `turn 1: ${summary(first)}\nturn 2: ${summary(second)}`;
  });
}

console.log("requests sent:");
for (const s of sent) {
  const portkey = Object.entries(s.headers).filter(([k]) => /^(x-portkey|authorization|x-goog)/i.test(k)).map(([k, v]) => `${k}: ${v}`).join("; ");
  console.log(`  ${s.status ?? "—"} ${hide(s.url)}\n      ${hide(portkey)}`);
}
process.exit(failed ? 1 : 0);
