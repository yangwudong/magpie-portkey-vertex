import assert from "node:assert/strict";
import { test } from "node:test";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { normalizeContext, type Api, type AssistantMessage, type Context, type Model, type SimpleStreamOptions } from "@earendil-works/pi-ai";
import { formToCredentials, portkeyLoginForm } from "../src/account.ts";
import plugin, {
  accountFormOf, CONFIG_PATH, isChatModel, createPortkeyStream, DEFAULT_SWITCHES, discoverGatewayModels, keyName, loadConfig,
  MAGPIE_PLUGINS_PATH, normalizeBaseUrl, readConfig, readMagpieOptions, toProviderModels, vertexBaseUrl, type PortkeyConfig,
} from "../index.ts";
import { claudeResponse, claudeText, claudeUsage, part, textChunks, usage, wireResponse, type AnthropicEvent, type Chunk } from "./wire.ts";

const MODELS = fileURLToPath(new URL("../models.json", import.meta.url));
const root = dirname(MODELS);
const noSettings = () => readConfig(join(tmpdir(), "portkey-vertex-no-such-config.json"), MODELS);

export const model: Model<Api> = {
  id: "gemini-3.1-pro-preview", name: "Test", provider: "portkey-vertex", api: "portkey-vertex-ai-sdk",
  baseUrl: "https://account-gateway.invalid/v1", reasoning: true, input: ["text", "image"],
  thinkingLevelMap: { off: null, minimal: null, low: "low", medium: "medium", high: "high", xhigh: null, max: null },
  contextWindow: 1_048_576, maxTokens: 65_536,
  cost: { input: 2, output: 12, cacheRead: 0.2, cacheWrite: 0 },
};
const flash25: Model<Api> = { ...model, id: "gemini-2.5-flash", thinkingLevelMap: undefined };
const context: Context = {
  systemPrompt: "You are helpful.",
  messages: [{ role: "user", content: "Hello", timestamp: 0 }],
  tools: [{ name: "lookup", description: "Look up a value", parameters: { type: "object", properties: { q: { type: "string" } } } }],
};

// The account as pi hands it to streamSimple: the resolved couriers among
// the request headers.
const account = {
  "x-portkey-account-base-url": "https://portkey.example/v1",
  "x-portkey-account-vertex-project": "my-proj",
  "x-portkey-account-vertex-location": "us-central1",
};
const STREAM_URL = (id = model.id) =>
  `https://portkey.example/v1/v1beta1/projects/my-proj/locations/us-central1/publishers/google/models/${id}:streamGenerateContent?alt=sse`;

async function ask(chunks: Chunk[] = textChunks(), ctx = context, extra: SimpleStreamOptions = {}, m = model, switches: Pick<PortkeyConfig, "log" | "retry" | "cacheTtl1h"> = DEFAULT_SWITCHES) {
  const captured: { url?: string; init?: RequestInit; body?: any; response?: any; raw: unknown[] } = { raw: [] };
  const stream = createPortkeyStream({ "x-portkey-provider": "@vertex-test", "x-portkey-config": "test-config" }, switches)(m, normalizeContext(ctx), {
    apiKey: "test-key", reasoning: "high", temperature: 0.2, headers: account,
    fetch: async (url, init) => {
      captured.url = String(url); captured.init = init; captured.body = JSON.parse(init?.body as string);
      return wireResponse(chunks);
    },
    onResponse: (response) => { captured.response = response; },
    onProviderStreamEvent: (data) => { captured.raw.push(data); },
    ...extra,
  });
  const seen = [];
  for await (const event of stream) seen.push(structuredClone(event));
  return { captured, seen, message: await stream.result() };
}

const replayOf = (message: AssistantMessage): Context => ({
  ...context, messages: [...context.messages, message, { role: "user", content: "Continue", timestamp: 1 }],
});

test("real Vertex request: routing, authentication, tools, thinking and a Unicode response", async () => {
  const { captured: c, seen, message } = await ask();
  assert.equal(message.stopReason, "stop", message.errorMessage ?? "");
  assert.deepEqual(message.content, [{ type: "text", text: "Hello 世界 🐦" }]);
  // Portkey's passthrough route, with the Vertex path the saved provider's
  // region host takes.
  assert.equal(c.url, STREAM_URL());
  const headers = new Headers(c.init?.headers);
  assert.equal(headers.get("x-portkey-api-key"), "test-key");
  assert.equal(headers.get("x-portkey-provider"), "@vertex-test");
  assert.equal(headers.get("x-portkey-config"), "test-config");
  // Neither the Portkey key nor any token goes where Google could read it,
  // and the account couriers stay home.
  assert.equal(headers.get("authorization"), null);
  assert.equal(headers.get("x-goog-api-key"), null);
  for (const name of Object.keys(account)) assert.equal(headers.get(name), null, name);
  assert.deepEqual(c.body.systemInstruction, { parts: [{ text: "You are helpful." }] });
  assert.deepEqual(c.body.contents, [{ role: "user", parts: [{ text: "Hello" }] }]);
  assert.equal(c.body.tools[0].functionDeclarations[0].name, "lookup");
  assert.deepEqual(c.body.tools[0].functionDeclarations[0].parametersJsonSchema, context.tools![0].parameters);
  assert.deepEqual(c.body.generationConfig.thinkingConfig, { thinkingLevel: "high", includeThoughts: true });
  assert.equal(c.body.generationConfig.maxOutputTokens, 65_536);
  assert.equal(c.body.generationConfig.temperature, 0.2);
  assert.equal(c.response.status, 200);
  assert.equal(c.response.headers["x-portkey-trace-id"], "trace-ok");
  assert.ok(c.raw.length > 0);
  assert.deepEqual(seen.map((e) => e.type), ["start", "text_start", "text_delta", "text_delta", "text_end", "done"]);
  // Gemini's prompt count includes the cached part; output includes thinking.
  assert.deepEqual({ ...message.usage, cost: undefined }, { input: 8, output: 9, reasoning: 2, cacheRead: 3, cacheWrite: 0, totalTokens: 20, cost: undefined });
  assert.ok(Math.abs(message.usage.cost.total - (8 * 2 + 9 * 12 + 3 * 0.2) / 1_000_000) < 1e-12);
});

test("the Vertex base URL keeps the gateway's /v1 and adds Vertex's own version", () => {
  assert.equal(vertexBaseUrl("https://api.portkey.ai/v1/", "p", "global"), "https://api.portkey.ai/v1/v1beta1/projects/p/locations/global/publishers/google");
  assert.equal(normalizeBaseUrl(" https://gw.example/v1/ "), "https://gw.example/v1");
  assert.throws(() => normalizeBaseUrl("https://api.portkey.ai"), /must end in \/v1/);
  assert.throws(() => normalizeBaseUrl("api.portkey.ai/v1"), /http/);
});

test("thinking maps to Gemini's own controls: levels for Gemini 3, budgets for 2.5, off where it can be", async () => {
  // Gemini 3: a level; one the model lacks moves to the nearest it has.
  const xhigh = await ask(textChunks(), context, { reasoning: "xhigh" });
  assert.deepEqual(xhigh.captured.body.generationConfig.thinkingConfig, { thinkingLevel: "high", includeThoughts: true });
  const minimal = await ask(textChunks(), context, { reasoning: "minimal" });
  assert.equal(minimal.captured.body.generationConfig.thinkingConfig.thinkingLevel, "low");
  // A Gemini 3 model that cannot turn thinking off thinks as little as it can.
  const off = await ask(textChunks(), context, { reasoning: undefined });
  assert.equal(off.captured.body.generationConfig.thinkingConfig.thinkingLevel, "low");
  assert.equal(off.captured.body.generationConfig.thinkingConfig.includeThoughts, undefined);
  // Gemini 2.5: a token budget, and thinking off is a budget of 0.
  const budget = await ask(textChunks(), context, { reasoning: "medium" }, flash25);
  assert.equal(budget.captured.url, STREAM_URL("gemini-2.5-flash"));
  assert.ok(budget.captured.body.generationConfig.thinkingConfig.thinkingBudget > 0);
  assert.equal(budget.captured.body.generationConfig.thinkingConfig.includeThoughts, true);
  const none = await ask(textChunks(), context, { reasoning: undefined }, flash25);
  assert.deepEqual(none.captured.body.generationConfig.thinkingConfig, { thinkingBudget: 0 });
  // A model that does not think is sent no thinking config at all.
  const plain = await ask(textChunks(), context, {}, { ...flash25, id: "gemini-2.0-flash", reasoning: false });
  assert.equal(plain.captured.body.generationConfig.thinkingConfig, undefined);
});

test("thinking streams as its own block, and signatures survive streaming and replay", async () => {
  const chunks = [
    part({ text: "Let me think", thought: true }),
    part({ text: " more", thought: true, thoughtSignature: "dGhpbms=" }),
    part({ text: "Answer", thoughtSignature: "dGV4dA==" }),
    part({ functionCall: { name: "lookup", args: { q: "x" } }, thoughtSignature: "Y2FsbA==" }, "STOP"),
  ];
  const { message, seen } = await ask(chunks);
  assert.equal(message.stopReason, "toolUse", message.errorMessage ?? "");
  const [thinking, text, call] = message.content as any[];
  assert.deepEqual(thinking, { type: "thinking", thinking: "Let me think more", thinkingSignature: "dGhpbms=" });
  assert.deepEqual(text, { type: "text", text: "Answer", textSignature: "dGV4dA==" });
  assert.equal(call.type, "toolCall");
  assert.deepEqual(call.arguments, { q: "x" });
  assert.equal(call.thoughtSignature, "Y2FsbA==");
  assert.deepEqual(seen.map((e) => e.type).filter((t) => /_(start|end)$/.test(t)), ["thinking_start", "thinking_end", "text_start", "text_end", "toolcall_start", "toolcall_end"]);

  // Replayed to the same model, each signature goes back on its own part.
  const replay = await ask(textChunks(), {
    ...replayOf(message),
    messages: [...context.messages, message, { role: "toolResult", toolCallId: call.id, toolName: "lookup", content: [{ type: "text", text: "42" }], isError: false, timestamp: 1 }],
  });
  assert.equal(replay.message.stopReason, "stop", replay.message.errorMessage ?? "");
  const turn = replay.captured.body.contents.find((c: any) => c.role === "model");
  assert.deepEqual(turn.parts, [
    { text: "Let me think more", thought: true, thoughtSignature: "dGhpbms=" },
    { text: "Answer", thoughtSignature: "dGV4dA==" },
    { functionCall: { name: "lookup", args: { q: "x" } }, thoughtSignature: "Y2FsbA==" },
  ]);
  const result = replay.captured.body.contents.at(-1);
  assert.equal(result.role, "user");
  assert.equal(result.parts[0].functionResponse.name, "lookup");
  assert.match(JSON.stringify(result.parts[0].functionResponse.response), /42/);
});

test("a signature on an empty part is kept and sent back", async () => {
  const { message } = await ask([part({ text: "Done" }), part({ text: "", thoughtSignature: "ZW5k" }, "STOP")]);
  assert.equal(message.stopReason, "stop", message.errorMessage ?? "");
  assert.deepEqual(message.content, [{ type: "text", text: "Done", textSignature: "ZW5k" }]);
  const replay = await ask(textChunks(), replayOf(message));
  assert.deepEqual(replay.captured.body.contents[1].parts, [{ text: "Done", thoughtSignature: "ZW5k" }]);
});

test("another model's turn is context: its signatures are dropped, its thinking becomes text", async () => {
  const foreign: AssistantMessage = {
    role: "assistant", api: model.api, provider: "other", model: "claude-x",
    content: [
      { type: "thinking", thinking: "Foreign reasoning", thinkingSignature: "Zm9yZWlnbg==" },
      { type: "text", text: "Foreign answer", textSignature: "Zm9yZWlnbg==" },
      { type: "toolCall", id: "call_1", name: "lookup", arguments: { q: "y" }, thoughtSignature: "Zm9yZWlnbg==" },
    ],
    usage: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } },
    stopReason: "toolUse", timestamp: 0,
  };
  const { captured, message } = await ask(textChunks(), {
    ...context,
    messages: [...context.messages, foreign, { role: "toolResult", toolCallId: "call_1", toolName: "lookup", content: [{ type: "text", text: "r" }], isError: false, timestamp: 1 }],
  });
  assert.equal(message.stopReason, "stop", message.errorMessage ?? "");
  const turn = captured.body.contents.find((c: any) => c.role === "model");
  assert.equal(turn.parts[0].text, "Foreign reasoning");
  assert.equal(turn.parts[0].thought, undefined);
  assert.ok(!JSON.stringify(turn).includes("Zm9yZWlnbg=="));
  // A Gemini 3 call without its signature gets the SDK's documented sentinel
  // rather than a 400.
  assert.equal(turn.parts[2].thoughtSignature, "skip_thought_signature_validator");
});

test("tool calls, text/image tool results and user images round-trip", async () => {
  const { message, seen } = await ask([part({ functionCall: { name: "lookup", args: { q: "世界" } } }, "STOP")]);
  assert.equal(message.stopReason, "toolUse", message.errorMessage ?? "");
  const call = message.content[0] as any;
  assert.equal(call.name, "lookup");
  assert.deepEqual(call.arguments, { q: "世界" });
  assert.equal(seen.filter((e) => e.type === "toolcall_end").length, 1);
  const image = { type: "image" as const, data: "iVBORw0KGgo=", mimeType: "image/png" };
  for (const isError of [false, true]) {
    const replay = await ask(textChunks(), { ...context, messages: [
      { role: "user", content: [{ type: "text", text: "See this" }, image], timestamp: 0 }, message,
      { role: "toolResult", toolCallId: call.id, toolName: "lookup", content: [{ type: "text", text: "result" }, image], isError, timestamp: 1 },
    ] });
    assert.equal(replay.message.stopReason, "stop", replay.message.errorMessage ?? "");
    const body = JSON.stringify(replay.captured.body.contents);
    assert.ok(replay.captured.body.contents[0].parts.some((p: any) => p.inlineData?.mimeType === "image/png"));
    const response = replay.captured.body.contents.at(-1).parts[0].functionResponse;
    assert.equal(response.name, "lookup");
    assert.match(JSON.stringify(response.response), isError ? /Error: result/ : /result/);
    // Gemini 3 takes the image inside the function response.
    assert.ok(response.parts?.some((p: any) => p.inlineData?.mimeType === "image/png"), body);
  }
});

test("parallel tool calls stream as separate blocks", async () => {
  const { message, seen } = await ask([
    { candidates: [{ content: { role: "model", parts: [
      { functionCall: { name: "lookup", args: { q: "a" } }, thoughtSignature: "c2lnQQ==" },
      { functionCall: { name: "lookup", args: { q: "b" } } },
    ] }, finishReason: "STOP" }], usageMetadata: usage },
  ]);
  assert.equal(message.stopReason, "toolUse", message.errorMessage ?? "");
  const [a, b] = message.content as any[];
  assert.deepEqual(a.arguments, { q: "a" });
  assert.deepEqual(b.arguments, { q: "b" });
  assert.notEqual(a.id, b.id);
  // Only the first of parallel calls carries a signature, as Gemini sends it.
  assert.equal(a.thoughtSignature, "c2lnQQ==");
  assert.equal(b.thoughtSignature, undefined);
  assert.equal(seen.filter((e) => e.type === "toolcall_end").length, 2);
});

test("length stops succeed; safety blocks, malformed calls and truncated streams fail", async () => {
  assert.equal((await ask([part({ text: "cut" }, "MAX_TOKENS")])).message.stopReason, "length");
  assert.equal((await ask([part({ text: "" }, "STOP")])).message.stopReason, "stop");

  const safety = await ask([{
    candidates: [{ content: { role: "model", parts: [{ text: "Partial" }] }, finishReason: "SAFETY", safetyRatings: [
      { category: "HARM_CATEGORY_DANGEROUS_CONTENT", probability: "HIGH", blocked: true },
      { category: "HARM_CATEGORY_HATE_SPEECH", probability: "NEGLIGIBLE" },
    ] }],
    usageMetadata: usage,
  }]);
  assert.equal(safety.message.stopReason, "error");
  assert.match(safety.message.errorMessage!, /^Response blocked by Vertex AI safety filtering \(finishReason: SAFETY\)/);
  assert.match(safety.message.errorMessage!, /DANGEROUS_CONTENT \(HIGH\)/);
  assert.doesNotMatch(safety.message.errorMessage!, /HATE_SPEECH/);

  const prompt = await ask([{ promptFeedback: { blockReason: "PROHIBITED_CONTENT", blockReasonMessage: "The prompt was blocked" }, usageMetadata: usage }]);
  assert.equal(prompt.message.stopReason, "error");
  assert.match(prompt.message.errorMessage!, /^The prompt was blocked by Vertex AI safety filtering \(finishReason: PROHIBITED_CONTENT\)/);

  const malformed = await ask([{ candidates: [{ finishReason: "MALFORMED_FUNCTION_CALL", finishMessage: "Malformed function call: lookup(" }], usageMetadata: usage }]);
  assert.equal(malformed.message.stopReason, "error");
  assert.match(malformed.message.errorMessage!, /MALFORMED_FUNCTION_CALL.*Vertex said: Malformed function call/);

  const truncated = await ask([part({ text: "Hel" })]);
  assert.equal(truncated.message.stopReason, "error");
  assert.match(truncated.message.errorMessage!, /ended before completion/);
});

test("an error Vertex sends inside the stream is named", async () => {
  const { message } = await ask([part({ text: "Hi" }), { error: { code: 400, message: "Request contains an invalid argument.", status: "INVALID_ARGUMENT" } }]);
  assert.equal(message.stopReason, "error");
  assert.match(message.errorMessage!, /^Vertex INVALID_ARGUMENT: Request contains an invalid argument\. \(HTTP 400\)/);
});

test("payload replacement, tool-choice none and observer errors", async () => {
  const { captured, message } = await ask(textChunks(), context, {
    toolChoice: "none", reasoning: undefined,
    onPayload: (body) => ({ ...body as object, custom: "modified" }),
    onProviderStreamEvent: () => { throw Error("observer failed"); },
  });
  assert.equal(message.stopReason, "stop", message.errorMessage ?? "");
  assert.equal(captured.body.custom, "modified");
  assert.deepEqual(captured.body.toolConfig, { functionCallingConfig: { mode: "NONE" } });
});

test("a failure that may pass is sent again on the same account, and the last reply reaches magpie", async () => {
  let calls = 0;
  let response: any;
  const stream = createPortkeyStream({}, DEFAULT_SWITCHES)(model, normalizeContext(context), {
    apiKey: "k", headers: account,
    fetch: async () => {
      calls++;
      return calls < 3
        ? new Response(JSON.stringify({ error: { code: 429, message: "Resource exhausted", status: "RESOURCE_EXHAUSTED" } }), { status: 429, headers: { "content-type": "application/json", "retry-after": "0" } })
        : wireResponse();
    },
    onResponse: (r) => { response = r; },
  });
  const message = await stream.result();
  assert.equal(message.stopReason, "stop", message.errorMessage ?? "");
  assert.equal(calls, 3);
  assert.equal(response.status, 200);
});

test("only a failure that may pass is retried, and only for as long as it may", async () => {
  const count = async (reply: () => Response, switches: Partial<Pick<PortkeyConfig, "retry">> = {}) => {
    let calls = 0;
    const stream = createPortkeyStream({}, { ...DEFAULT_SWITCHES, ...switches })(model, normalizeContext(context), {
      apiKey: "k", headers: account,
      fetch: async () => { calls++; return reply(); },
    });
    await stream.result();
    return calls;
  };
  const status = (code: number, headers: Record<string, string> = {}) => () =>
    new Response(JSON.stringify({ error: { code, message: "no" } }), { status: code, headers: { "content-type": "application/json", "retry-after": "0", ...headers } });
  for (const code of [429, 408, 500, 502, 503, 504]) assert.equal(await count(status(code)), 3, `HTTP ${code}`);
  for (const code of [400, 401, 403, 404, 412, 446]) assert.equal(await count(status(code)), 1, `HTTP ${code}`);
  assert.equal(await count(status(429), { retry: 0 }), 1);
  assert.equal(await count(status(429), { retry: 5 }), 6);
  assert.equal(await count(status(429, { "retry-after": "60" })), 1);
  assert.equal(await count(status(429, { "retry-after-ms": "120000" })), 1);
});

test("the waits between tries follow Retry-After, else back off from a second, and an abort ends them", async () => {
  const waits: number[] = [];
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = ((fn: () => void, ms?: number) => { if (ms && ms >= 500) waits.push(ms); return realSetTimeout(fn, 0); }) as typeof setTimeout;
  try {
    const run = async (headers: Record<string, string>, retry = 3) => {
      waits.length = 0;
      const stream = createPortkeyStream({}, { ...DEFAULT_SWITCHES, retry })(model, normalizeContext(context), {
        apiKey: "k", headers: account,
        fetch: async () => new Response("{}", { status: 503, headers }),
      });
      await stream.result();
      return [...waits];
    };
    assert.deepEqual(await run({}), [1000, 2000, 4000]);
    assert.deepEqual(await run({ "retry-after": "3" }, 2), [3000, 3000]);
    assert.deepEqual(await run({ "retry-after-ms": "1500" }, 2), [1500, 1500]);
    assert.deepEqual(await run({ "retry-after": "25" }), [25000, 25000]);
  } finally {
    globalThis.setTimeout = realSetTimeout;
  }
  const abort = new AbortController();
  let calls = 0;
  const started = Date.now();
  const message = await createPortkeyStream({}, DEFAULT_SWITCHES)(model, normalizeContext(context), {
    apiKey: "k", headers: account, signal: abort.signal,
    fetch: async () => { calls++; realSetTimeout(() => abort.abort(), 20); return new Response("{}", { status: 503, headers: { "retry-after": "30" } }); },
  }).result();
  assert.equal(message.stopReason, "aborted");
  assert.equal(calls, 1);
  assert.ok(Date.now() - started < 5000, "the 30s wait was not waited out");
});

test("a failure names the gateway's trace and says why it was refused", async () => {
  const refused = async (status: number, body: unknown, headers: Record<string, string> = {}) => {
    const { message } = await ask([], context, {
      fetch: async () => new Response(typeof body === "string" ? body : JSON.stringify(body), {
        status, headers: { "content-type": "application/json", "x-portkey-trace-id": "trace-abc-123", "retry-after": "0", ...headers },
      }),
    });
    return message.errorMessage ?? "";
  };
  // Portkey's own refusal: its words, its code, and the trace to find it by.
  const portkey = await refused(403, { message: "Portkey Error: Forbidden!. Error Code: 033", error: { code: "033" } });
  assert.match(portkey, /^Portkey refused the request \(HTTP 403\)/);
  assert.match(portkey, /Error Code: 033/);
  assert.match(portkey, /Portkey trace id: trace-abc-123/);
  assert.match(portkey, /API key's scopes/);
  assert.match(await refused(412, { message: "Budget exhausted" }), /a budget is exhausted \(HTTP 412\)/);
  // Google's refusal of the service account: the permission is named, the
  // project in Google's sentence is not.
  const iam = await refused(403, { error: { code: 403, status: "PERMISSION_DENIED", message: "Permission 'aiplatform.endpoints.predict' denied on resource '//aiplatform.googleapis.com/projects/secret-proj-123/locations/us-central1/publishers/google/models/gemini-3.1-pro-preview' (or it may not exist)." } });
  assert.match(iam, /^Google Cloud denied aiplatform\.endpoints\.predict to the credentials behind this Portkey provider \(HTTP 403\)/);
  assert.match(iam, /Vertex AI User role/);
  assert.doesNotMatch(iam, /secret-proj-123/);
  const disabled = await refused(403, [{ error: { code: 403, status: "PERMISSION_DENIED", message: "Vertex AI API has not been used in project secret-proj-123 before or it is disabled.", details: [{ reason: "SERVICE_DISABLED" }] } }]);
  assert.match(disabled, /Vertex AI API is not enabled/);
  assert.doesNotMatch(disabled, /secret-proj-123/);
  assert.match(await refused(401, { error: { code: 401, status: "UNAUTHENTICATED", message: "Request had invalid authentication credentials." } }), /service account saved on the Portkey Vertex AI provider/);
  // Throttling is not a refusal: it keeps the SDK's wording, with the trace.
  const throttled = await refused(429, { error: { code: 429, status: "RESOURCE_EXHAUSTED", message: "Resource exhausted. Please try again later." } });
  assert.doesNotMatch(throttled, /refused/);
  assert.match(throttled, /Resource exhausted/);
  assert.match(throttled, /Portkey trace id: trace-abc-123/);
  // A failure the gateway does not own keeps the SDK's own account.
  const down = await refused(502, "<html><body>502 Bad Gateway</body></html>");
  assert.doesNotMatch(down, /scopes|refused/);
  assert.match(down, /HTTP 502/);
  assert.doesNotMatch(await refused(500, "boom", { "x-portkey-trace-id": "" }), /trace id/);
  // A Vertex 400 (a bad request) keeps the SDK's wording too.
  const invalid = await refused(400, { error: { code: 400, status: "INVALID_ARGUMENT", message: "Unable to submit request because it has an empty text parameter." } });
  assert.doesNotMatch(invalid, /Portkey refused|saved/);
  assert.match(invalid, /empty text parameter/);
  // An organization's Block Inline Configs, with the body Portkey documents.
  const blocked = (code: string, field: string) => ({
    status: "failure",
    error: { code, message: `Inline ${field} is not allowed when saved-only mode is enabled.`, field },
    message: `Inline ${field} is not allowed when saved-only mode is enabled.`,
  });
  const provider = await refused(400, blocked("inline_provider_blocked", "x-portkey-provider"));
  assert.match(provider, /^Portkey refused the request: inline_provider_blocked \(HTTP 400\)/);
  assert.match(provider, /@your-provider/);
  assert.match(await refused(400, blocked("inline_config_blocked", "x-portkey-config")), /configId/);
  // A guardrail: one that refuses DO NOT TRACK is told to turn logging on.
  assert.match(await refused(446, { error: { message: "Header Check failed: x-portkey-debug matched false" } }), /turn the log switch on/);
  assert.match(await refused(446, { error: { message: "PII detected" } }), /organization's policy/);
});

test("a timeout is reported as one, and an abort as an abort", async () => {
  const hang = async (_url: unknown, init?: RequestInit) => new Promise<Response>((_resolve, reject) => {
    const signal = init?.signal!;
    if (signal.aborted) reject(signal.reason);
    else signal.addEventListener("abort", () => reject(signal.reason), { once: true });
  });
  const timed = await ask([], context, { timeoutMs: 20, fetch: hang as typeof fetch });
  assert.equal(timed.message.stopReason, "error");
  assert.match(timed.message.errorMessage!, /timed out: nothing came for 20 ms/);
  const abort = new AbortController();
  const pending = ask([], context, { signal: abort.signal, fetch: hang as typeof fetch });
  abort.abort();
  assert.equal((await pending).message.stopReason, "aborted");
});

test("a request without a key or an account gateway is refused before anything is sent", async () => {
  let sent = false;
  const fetch = async () => { sent = true; return wireResponse(); };
  assert.match((await ask([], context, { apiKey: undefined, fetch })).message.errorMessage!, /no account is signed in/);
  for (const headers of [{}, { "x-portkey-account-base-url": "https://gw.example/v1" }] as Record<string, string>[]) {
    const message = await createPortkeyStream({})(model, normalizeContext(context), { apiKey: "pk-keep-me-home", headers, fetch }).result();
    assert.equal(message.stopReason, "error");
    assert.match(message.errorMessage!, /carries no gateway, project or location/);
  }
  assert.equal(sent, false);
});

test("template headers resolve against the account env, and the couriers never leave", async () => {
  const seen: Array<{ url: string; headers: Headers }> = [];
  const config = noSettings();
  const send = (env?: Record<string, string>) => createPortkeyStream({ ...config.headers, "x-portkey-config": "fixed" })(model, normalizeContext(context), {
    apiKey: "k",
    env: { PORTKEY_BASE_URL: "https://env.example/v1", VERTEX_PROJECT: "env-proj", VERTEX_LOCATION: "global", ...env },
    fetch: async (url: any, init: any) => { seen.push({ url: String(url), headers: new Headers(init?.headers) }); return wireResponse(); },
  }).result();
  assert.equal((await send({ PORTKEY_PROVIDER: "@vertex-env" })).stopReason, "stop");
  assert.equal((await send()).stopReason, "stop");
  assert.equal(seen[0].url, `https://env.example/v1/v1beta1/projects/env-proj/locations/global/publishers/google/models/${model.id}:streamGenerateContent?alt=sse`);
  assert.equal(seen[0].headers.get("x-portkey-provider"), "@vertex-env");
  assert.equal(seen[0].headers.get("x-portkey-config"), "fixed");
  // Without the env's answer, the header is left out rather than sent as `$VAR`.
  assert.equal(seen[1].headers.get("x-portkey-provider"), null);
  for (const { headers } of seen) {
    for (const [name] of headers) assert.ok(!name.startsWith("x-portkey-account-"), name);
  }
});

test("the switches reach the gateway as headers, and a header set by hand wins", async () => {
  const capture = async (headers: Record<string, string>, switches: Partial<Pick<PortkeyConfig, "log" | "retry">> = {}) => {
    const seen = new Headers();
    const stream = createPortkeyStream(headers, { ...DEFAULT_SWITCHES, ...switches })(model, normalizeContext(context), {
      apiKey: "k", headers: account,
      fetch: async (_url, init) => { for (const [k, v] of new Headers(init?.headers)) seen.append(k, v); return wireResponse(); },
    });
    assert.equal((await stream.result()).stopReason, "stop");
    return seen;
  };
  assert.equal((await capture({})).get("x-portkey-debug"), "false");
  assert.equal((await capture({}, { log: true })).get("x-portkey-debug"), null);
  assert.equal((await capture({ "x-portkey-debug": "true" })).get("x-portkey-debug"), "true");
  assert.equal((await capture({ "X-Portkey-Debug": "false" }, { log: true })).get("x-portkey-debug"), "false");
  for (const retry of [0, 2, 5]) assert.equal((await capture({}, { retry })).get("x-portkey-config"), null, `retry ${retry}`);
  assert.equal((await capture({ "x-portkey-config": "pc-saved" }, { retry: 3 })).get("x-portkey-config"), "pc-saved");
});

// ---- the plugin, its catalog and its config ----------------------------------------

test("the plugin registers its provider, models and sign-in", () => {
  let registered: any;
  plugin({ registerProvider: (id: string, options: unknown) => { registered = { id, options }; } } as any);
  assert.equal(registered.id, "portkey-vertex");
  const catalog = JSON.parse(readFileSync(MODELS, "utf8"));
  assert.equal(registered.options.models.length, catalog.length);
  const pro = registered.options.models.find((m: any) => m.id === "gemini-3.1-pro-preview");
  assert.equal(pro.name, "Gemini 3.1 Pro Preview");
  assert.equal(pro.contextWindow, 1_048_576);
  assert.deepEqual(pro.input, ["text", "image"]);
  assert.equal(typeof registered.options.refreshModels, "function");
  assert.equal(typeof registered.options.oauth.login, "function");
  assert.match(registered.options.baseUrl, /\.invalid\//);
});

test("bare ids take Gemini defaults by generation", () => {
  const models: any[] = toProviderModels([{ id: "gemini-9-future" }, { id: "gemini-2.5-flash-x" }, { id: "gemini-2.0-flash" }], {});
  const [future, flash25x, flash20] = models;
  assert.equal(future.reasoning, true);
  assert.equal(future.contextWindow, 1_048_576);
  assert.equal(future.maxTokens, 65_536);
  assert.equal(flash25x.reasoning, true);
  assert.equal(flash20.reasoning, false);
  assert.equal(flash20.maxTokens, 8192);
});

// A form sign-in's credential: the key plus the account's routing.
const formCredential = {
  type: "oauth", access: "pk-test", refresh: "pk-test", expires: 4_102_444_800_000,
  env: { PORTKEY_BASE_URL: "https://portkey.example/v1", PORTKEY_PROVIDER: "@vertex-test", VERTEX_PROJECT: "my-proj", VERTEX_LOCATION: "us-central1" },
};
const discoveryContext = (overrides: Record<string, unknown> = {}) => ({
  credential: formCredential, baseUrl: "https://ignored.example/v1", allowNetwork: true, signal: new AbortController().signal, ...overrides,
});

test("model discovery lists the chat models the provider's Model Catalog allows", async () => {
  const config = noSettings();
  let sent: { url: string; init: RequestInit } | undefined;
  // Portkey's integrated list, as the gateway answers it for a Vertex provider.
  const catalogEntry = (slug: string) => ({ id: `@vertex-test/${slug}`, slug, canonical_slug: slug, object: "model" });
  const send = async (url: any, init: any) => {
    sent = { url: String(url), init };
    return new Response(JSON.stringify({ object: "list", data: [
      "gemini-2.5-pro", "gemini-9-future", "anthropic.claude-opus-5-5", "anthropic.claude-sonnet-9-9",
      "gemini-2.5-flash-image", "gemini-3.1-flash-tts", "imagen-4.0-generate-001", "endpoints.1234567890", "gemini-embedding-2",
    ].map(catalogEntry) }), { status: 200 });
  };
  const models = await discoverGatewayModels(config, discoveryContext() as any, send as any);
  assert.deepEqual(models.map((m: any) => m.id), ["gemini-2.5-pro", "gemini-9-future", "anthropic.claude-opus-5-5", "anthropic.claude-sonnet-9-9"]);
  // Bundled entries keep their metadata; new ones get their family's defaults.
  assert.equal((models[0] as any).name, "Gemini 2.5 Pro");
  assert.equal((models[2] as any).name, "Claude Opus 5.5");
  assert.equal((models[2] as any).cost.cacheWrite, 5);
  const future = models[3] as any;
  assert.equal(future.contextWindow, 1_000_000);
  assert.deepEqual(future.thinkingLevelMap, { xhigh: "xhigh", max: "max", off: null });
  assert.equal(sent!.url, "https://portkey.example/v1/models");
  const headers = new Headers(sent!.init.headers);
  assert.equal(headers.get("x-portkey-fetch-integrated-models"), "true");
  assert.equal(headers.get("x-portkey-api-key"), "pk-test");
  assert.equal(headers.get("authorization"), null);
  assert.equal(headers.get("x-portkey-provider"), "@vertex-test");
  for (const [name] of headers) assert.ok(!name.startsWith("x-portkey-account-"), name);
});

test("which models can hold a conversation", () => {
  for (const id of ["gemini-4-neon", "gemini-3.1-pro-preview", "gemini-2.5-flash-lite", "anthropic.claude-opus-5-5", "anthropic.claude-sonnet-4@20250514"]) assert.ok(isChatModel(id), id);
  for (const id of ["gemini-2.5-flash-image", "gemini-3.1-flash-tts", "gemini-3.5-transcribe", "gemini-live-2.5-flash-native-audio", "gemini-embedding-2",
    "gemini-nano-banana-2.1", "gemini-omni-1.2-flash", "imagen-4.0-generate-001", "endpoints.381", "text-embedding-005"]) assert.ok(!isChatModel(id), id);
});

test("models from the config file are kept, whatever the provider lists", async () => {
  const temp = mkdtempSync(join(tmpdir(), "portkey-vertex-keep-"));
  try {
    const path = join(temp, "config.json");
    writeFileSync(path, JSON.stringify({ models: ["gemini-hidden-1"] }));
    const config = readConfig(path, MODELS);
    const models = await discoverGatewayModels(config, discoveryContext() as any, async () => new Response(JSON.stringify({ data: [{ slug: "gemini-4-neon" }] })));
    assert.deepEqual(models.map((m: any) => m.id), ["gemini-4-neon", "gemini-hidden-1"]);
  } finally { rmSync(temp, { recursive: true }); }
});

test("model discovery fails closed and keeps the catalog", async () => {
  const config = noSettings();
  const offline = await discoverGatewayModels(config, discoveryContext({ allowNetwork: false }) as any, async () => { throw new Error("must not be called"); });
  assert.equal(offline.length, config.models.length);
  const quiet: string[] = [];
  assert.equal((await discoverGatewayModels(config, discoveryContext() as any, async () => new Response("no", { status: 404 }), (m) => quiet.push(m))).length, config.models.length);
  assert.deepEqual(quiet, []);
  await assert.rejects(() => discoverGatewayModels(config, discoveryContext() as any, async () => new Response("boom", { status: 500 })), /answered 500/);
  for (const credential of [{ type: "oauth" }, { type: "api_key", key: "pk-old" }, { ...formCredential, env: { PORTKEY_BASE_URL: "https://x/v1", PORTKEY_PROVIDER: "@p" } }]) {
    await assert.rejects(
      () => discoverGatewayModels(config, discoveryContext({ credential }) as any, async () => { throw new Error("must not be called"); }),
      /carries no gateway/,
    );
  }
});

test("a refused model list keeps the catalog and says why", async () => {
  const config = noSettings();
  const refused = async (response: Response) => {
    const logged: string[] = [];
    const models = await discoverGatewayModels(config, discoveryContext() as any, async () => response, (m) => logged.push(m));
    assert.equal(models.length, config.models.length);
    assert.equal(logged.length, 1);
    return logged[0];
  };
  const portkey = await refused(new Response(JSON.stringify({ status: "failure", message: "Portkey Error: Forbidden!. Error Code: 033", error: { message: "Portkey Error: Forbidden!. Error Code: 033", code: "033" } }), { status: 403 }));
  assert.match(portkey, /^portkey-vertex: Portkey refused the request \(HTTP 403\)/);
  assert.match(portkey, /completions\.write/);
  assert.equal(portkey.match(/Error Code: 033/g)?.length, 1);
  const gcp = await refused(new Response(JSON.stringify({ error: { code: 403, status: "PERMISSION_DENIED", message: "Permission 'aiplatform.models.list' denied on resource 'projects/secret-1'." } }), { status: 403 }));
  assert.match(await refused(new Response(JSON.stringify({ data: [{ slug: "imagen-4" }] }), { status: 200 })), /allows no chat model/);
  assert.match(gcp, /Google Cloud denied aiplatform\.models\.list/);
  assert.doesNotMatch(gcp, /secret-1/);
  // An empty list is said once, in one sentence.
  const empty = await refused(new Response(JSON.stringify({ data: [] }), { status: 200 }));
  assert.equal(empty, "portkey-vertex: the provider listed no models; the built-in catalog stays");
  // A body that is no list keeps the gateway's own words.
  assert.match(await refused(new Response("<html>oops</html>", { status: 200 })), /HTTP 200/);
  // A budget is a refusal like the others: the catalog stays.
  assert.match(await refused(new Response(JSON.stringify({ message: "Budget exhausted" }), { status: 412 })), /a budget is exhausted \(HTTP 412\).*Raise or wait for the budget/);
  const policy = await refused(new Response(JSON.stringify({ status: "failure", error: { code: "inline_provider_blocked", message: "no" } }), { status: 400 }));
  assert.match(policy, /inline_provider_blocked/);
  assert.doesNotMatch(policy, /Chat (is|may be) unaffected/);
});

test("the sign-in form asks four fields and reads the project and region from Portkey", async () => {
  let registered: any;
  plugin({ registerProvider: (_id: string, options: unknown) => { registered = options; } } as any);
  const fields = {
    base: "Portkey gateway base URL",
    slug: "Portkey provider slug (x-portkey-provider)",
    key: "Portkey API key",
    name: "Account name (optional, leave empty to use part of the key)",
  };
  // Portkey's control plane, as it answers Retrieve Provider and List
  // Providers: the region on model_config, the project in the service
  // account (its private key masked out).
  const controlPlane = (providers: Record<string, unknown>, list?: unknown[]) => {
    const asked: string[] = [];
    const send = (async (url: any, init: any) => {
      asked.push(`${String(url)} ${new Headers(init?.headers).get("x-portkey-api-key")}`);
      const path = new URL(String(url)).pathname.replace(/^\/v1/, "");
      if (path === "/providers") return list ? new Response(JSON.stringify({ object: "list", total: list.length, data: list })) : new Response("{}", { status: 403 });
      const slug = decodeURIComponent(path.replace(/^\/providers\//, ""));
      return slug in providers ? new Response(JSON.stringify(providers[slug])) : new Response(JSON.stringify({ message: "not found" }), { status: 404 });
    }) as typeof fetch;
    return { send, asked };
  };
  const vertex = (project: string | undefined, region: string, projectField = false) => ({
    ai_provider_name: "vertex-ai",
    model_config: { vertexRegion: region, vertexAuthType: projectField ? "basic" : "serviceAccount", ...(projectField ? { vertexProjectId: project } : { vertexServiceAccountJson: { project_id: project, client_id: "1" } }) },
  });
  const signIn = async (answers: Record<string, string>, send: typeof fetch) => {
    const asked: Array<{ message: string; placeholder?: string }> = [];
    let announcedUrl: string | undefined;
    const form = await portkeyLoginForm({
      onPrompt: async (prompt: { message: string; placeholder?: string }) => { asked.push(prompt); return answers[prompt.message] ?? Object.entries(answers).find(([k]) => prompt.message.startsWith(k))?.[1] ?? ""; },
      onAuth: (info: { url?: string }) => { announcedUrl = info.url; },
      onProgress: () => {}, onDeviceCode: () => {}, onSelect: async () => undefined,
    } as any, { controlPlaneUrl: "https://cp.example/v1", fetch: send, finishHoldMs: 0 });
    return { form, credentials: formToCredentials(form), asked, announcedUrl };
  };

  const cp = controlPlane({ "vertex-form": vertex("proj-a", "US-Central1") });
  const first = await signIn({ [fields.base]: "https://gw.form.example/v1/", [fields.slug]: "@vertex-form", [fields.key]: "pk-form-a" }, cp.send);
  assert.deepEqual(first.asked, [
    { message: fields.base, placeholder: "https://api.portkey.ai/v1" },
    { message: fields.slug, placeholder: "@your-vertex-provider" },
    { message: fields.key, placeholder: "pk-…" },
    { message: fields.name, placeholder: "API key pk-f…rm-a" },
  ]);
  // Asked of the control plane with the account's own key, not the gateway.
  assert.deepEqual(cp.asked, ["https://cp.example/v1/providers/vertex-form pk-form-a"]);
  assert.equal(first.announcedUrl, undefined);
  assert.deepEqual(first.credentials.env, {
    PORTKEY_BASE_URL: "https://gw.form.example/v1", PORTKEY_PROVIDER: "@vertex-form", VERTEX_PROJECT: "proj-a", VERTEX_LOCATION: "us-central1",
  });
  assert.equal(first.credentials.accountId, "API key pk-f…rm-a");
  assert.ok(first.credentials.expires > Date.now() + 3650 * 24 * 3600 * 1000);
  assert.deepEqual(accountFormOf(first.credentials), first.form);

  // A provider saved with a project field rather than a service account.
  const basic = await signIn({ [fields.slug]: "@b", [fields.key]: "pk-b", [fields.name]: "  Team B  " }, controlPlane({ b: vertex("proj-b", "global", true) }).send);
  assert.equal(basic.form.project, "proj-b");
  assert.equal(basic.form.name, "Team B");
  assert.equal(basic.form.baseUrl, "https://api.portkey.ai/v1");

  // The slug's own provider has nothing: the first Vertex provider of the
  // key that has both values is used.
  const fallback = controlPlane(
    { empty: vertex(undefined, "global"), other: vertex("proj-other", "europe-west4"), second: vertex("proj-second", "us") },
    [{ slug: "empty", provider: "vertex-ai" }, { slug: "aws", provider: "bedrock" }, { slug: "other", provider: "vertex-ai" }, { slug: "second", provider: "vertex-ai" }],
  );
  const firstNonEmpty = await signIn({ [fields.slug]: "@empty", [fields.key]: "pk-c" }, fallback.send);
  assert.deepEqual([firstNonEmpty.form.project, firstNonEmpty.form.location], ["proj-other", "europe-west4"]);
  assert.ok(!fallback.asked.some((a) => a.includes("/providers/aws")));

  // Nothing to be read: the form asks for both, and says why.
  const manual = await signIn({
    [fields.slug]: "@nope", [fields.key]: "pk-d",
    "Google Cloud project ID of the Portkey provider": "proj-manual", "Vertex AI region of the Portkey provider": "global",
  }, controlPlane({}).send);
  assert.equal(manual.asked.length, 6);
  // A slug Portkey does not know borrows no other provider's project.
  assert.match(manual.asked[3].message, /Portkey did not say \(@nope: GET \/providers\/nope answered 404\)$/);
  assert.deepEqual([manual.form.project, manual.form.location], ["proj-manual", "global"]);

  const ok = { [fields.slug]: "@vertex-form", [fields.key]: "pk" };
  await assert.rejects(() => signIn({ ...ok, [fields.slug]: "" }, cp.send), /provider slug is required.*@your-vertex-provider/);
  await assert.rejects(() => signIn({ ...ok, [fields.key]: "" }, cp.send), /API key is required/);
  await assert.rejects(() => signIn({ ...ok, [fields.base]: "https://api.portkey.ai" }, cp.send), /must end in \/v1/);
  await assert.rejects(() => signIn({ [fields.slug]: "@x", [fields.key]: "pk" }, controlPlane({}).send), /project ID is required/);
  // The registered login reads the control plane named in the config.
  assert.equal(typeof registered.oauth.login, "function");
});

test("derived account names tell keys apart without showing them", () => {
  assert.notEqual(keyName("Abcd1234567890xyzAAAA"), keyName("Abcd1234567890xyzBBBB"));
  assert.equal(keyName("Abcd1234567890xyzAAAA"), "API key Abcd…AAAA");
  assert.equal(keyName("short"), "API key");
});

test("config validation covers headers, models, switches and secret fields", () => {
  const temp = mkdtempSync(join(tmpdir(), "portkey-vertex-config-"));
  try {
    const path = join(temp, "config.json");
    const models = join(temp, "models.json");
    const read = (config: unknown, modelsList: unknown = ["gemini-1"]) => {
      writeFileSync(models, JSON.stringify(modelsList));
      writeFileSync(path, JSON.stringify(config));
      return readConfig(path, models);
    };
    assert.deepEqual(read({}).headers, {
      "x-portkey-provider": "$PORTKEY_PROVIDER",
      "x-portkey-account-base-url": "$PORTKEY_BASE_URL",
      "x-portkey-account-vertex-project": "$VERTEX_PROJECT",
      "x-portkey-account-vertex-location": "$VERTEX_LOCATION",
    });
    assert.throws(() => read({}, []), /non-empty array/);
    assert.throws(() => read({ configId: [] }), /configId must be a string/);
    assert.equal(read({}).log, false);
    assert.equal(read({ log: true }).log, true);
    for (const log of ["false", 0, null]) assert.throws(() => read({ log }), /log must be true or false/);
    assert.equal(read({}).retry, 2);
    for (const retry of [-1, 6, 1.5, "3", null]) assert.throws(() => read({ retry }), /retry must be a whole number from 0 to 5/);
    assert.throws(() => read({ headers: [] }), /headers must be an object/);
    assert.throws(() => read({ headers: { "x-ok": 1 } }), /must be a string/);
    for (const field of ["apiKey", "api_key", "authToken", "virtualKey", "credentials", "serviceAccount"]) {
      assert.throws(() => read({ [field]: "s" }), /secret/);
    }
    for (const header of ["Authorization", "x-goog-api-key", "x-portkey-api-key"]) {
      assert.throws(() => read({ headers: { [header]: "s" } }), /secret/);
    }
    assert.equal(read({ configId: "pc-1" }).headers["x-portkey-config"], "pc-1");
    const extra = read({ models: ["gemini-hidden-1", { id: "gemini-1", name: "Renamed" }] }, ["gemini-1", "gemini-2"]);
    assert.deepEqual(extra.models.map((m) => m.id), ["gemini-2", "gemini-hidden-1", "gemini-1"]);
    assert.equal(extra.models.find((m) => m.id === "gemini-1")?.name, "Renamed");
    for (const [entry, error] of [
      [{ id: "g", contextwindow: 1 }, /unknown field contextwindow/],
      [{ id: "g", maxTokens: 0 }, /maxTokens must be a whole number/],
      [{ id: "g", input: ["text", "audio"] }, /input must be a list/],
      [{ id: "g", cost: { inptu: 1 } }, /unknown cost field inptu/],
      [{ id: "g", thinkingLevelMap: { ultra: "high" } }, /not a thinking level/],
    ] as const) assert.throws(() => read({ models: [entry] }), error as RegExp);
    // The bundled catalog passes its own checks.
    assert.ok(noSettings().models.length > 0);
  } finally { rmSync(temp, { recursive: true }); }
});

test("a broken config falls back to the catalog and says why", () => {
  const temp = mkdtempSync(join(tmpdir(), "portkey-vertex-broken-"));
  try {
    const path = join(temp, "config.json");
    const logged: string[] = [];
    writeFileSync(path, "{ not json");
    const config = loadConfig(path, MODELS, (m) => logged.push(m));
    assert.equal(config.models.length, noSettings().models.length);
    assert.equal(config.log, false);
    assert.match(logged[0], /ignoring .*config\.json, using the built-in catalog only: Unable to read/);
    writeFileSync(path, JSON.stringify({ models: ["gemini-x"] }));
    assert.equal(loadConfig(path, MODELS, (m) => logged.push(m)).models.at(-1)!.id, "gemini-x");
    assert.equal(logged.length, 1);
  } finally { rmSync(temp, { recursive: true }); }
});

test("the config lives in magpie's folder, and tests stay off the user's own", () => {
  assert.equal(CONFIG_PATH, process.env.PORTKEY_VERTEX_CONFIG);
  assert.equal(MAGPIE_PLUGINS_PATH(), process.env.PORTKEY_VERTEX_PLUGINS);
});

test("the options magpie's editor opens on are the defaults the code falls back to", () => {
  const { magpie } = JSON.parse(readFileSync(join(root, "package.json"), "utf8")) as { magpie: { options?: Record<string, unknown> } };
  assert.deepEqual(magpie.options, DEFAULT_SWITCHES);
});

test("magpie's plugin options sit over the config file, found however the plugin was added", () => {
  const temp = mkdtempSync(join(tmpdir(), "portkey-vertex-magpie-"));
  try {
    const configPath = join(temp, "config.json");
    const plugins = join(temp, "plugins.json");
    const name = JSON.parse(readFileSync(join(root, "package.json"), "utf8")).name as string;
    const switches = (config: PortkeyConfig) => ({ log: config.log, retry: config.retry, cacheTtl1h: config.cacheTtl1h });
    const load = (logged: string[] = []) => loadConfig(configPath, MODELS, (m) => logged.push(m), readMagpieOptions(plugins, name, (m) => logged.push(m), root));
    const writeOptions = (options: unknown, spec: unknown = name) => writeFileSync(plugins, JSON.stringify({ plugins: [{ spec, options }] }));

    writeFileSync(configPath, "{}");
    assert.deepEqual(switches(load()), DEFAULT_SWITCHES);
    writeFileSync(configPath, JSON.stringify({ log: true, retry: 1 }));
    assert.deepEqual(switches(load()), { log: true, retry: 1, cacheTtl1h: false });
    // magpie saves the spec as added, with its version or tag on.
    for (const spec of [name, `${name}@latest`, `${name}@0.1.0`, root, `file://${root}`]) {
      writeOptions({ log: false, retry: 4, cacheTtl1h: true }, spec);
      assert.deepEqual(switches(load()), { log: false, retry: 4, cacheTtl1h: true }, spec);
    }
    writeOptions({ log: false }, `${name}-fork@latest`);
    assert.deepEqual(switches(load()), { log: true, retry: 1, cacheTtl1h: false });
    // A git spec: by the package bun installed it as.
    mkdirSync(join(temp, "plugins"));
    writeFileSync(join(temp, "plugins", "package.json"), JSON.stringify({ dependencies: { [name]: "github:yangwudong/magpie-portkey-vertex#v0.1.0" } }));
    writeOptions({ retry: 0 }, "github:yangwudong/magpie-portkey-vertex#v0.1.0");
    assert.equal(load().retry, 0);
    // A mistyped switch is refused rather than dropped in silence.
    writeOptions({ logs: false });
    const warned: string[] = [];
    assert.deepEqual(switches(load(warned)), { log: true, retry: 1, cacheTtl1h: false });
    assert.match(warned.at(-1)!, /unknown field logs \(known: log, retry, cacheTtl1h\)/);
    writeFileSync(plugins, "{ not json");
    assert.match((load(warned), warned.at(-1)!), /ignoring magpie's plugin options/);
  } finally { rmSync(temp, { recursive: true }); }
});

// ---- Claude on Vertex: Anthropic's Messages through streamRawPredict -------------

const claude: Model<Api> = {
  ...model, id: "anthropic.claude-opus-5-5", name: "Claude Opus 5.5",
  thinkingLevelMap: { minimal: null, low: "low", medium: "medium", high: "high", xhigh: "xhigh", max: "max", off: null },
  contextWindow: 1_000_000, maxTokens: 128_000, cost: { input: 4, output: 20, cacheRead: 0.2, cacheWrite: 5 },
};
const CLAUDE_URL = "https://portkey.example/v1/v1/projects/my-proj/locations/us-central1/publishers/anthropic/models/claude-opus-5-5:streamRawPredict";
async function askClaude(events: AnthropicEvent[] = claudeText(), ctx = context, extra: SimpleStreamOptions = {}, m = claude, switches = DEFAULT_SWITCHES as Pick<PortkeyConfig, "log" | "retry" | "cacheTtl1h">) {
  const captured: { url?: string; init?: RequestInit; body?: any } = {};
  const stream = createPortkeyStream({ "x-portkey-provider": "@vertex-test" }, switches)(m, normalizeContext(ctx), {
    apiKey: "test-key", reasoning: "high", temperature: 0.2, headers: account,
    fetch: async (url, init) => { captured.url = String(url); captured.init = init; captured.body = JSON.parse(init?.body as string); return claudeResponse(events); },
    ...extra,
  });
  const seen = [];
  for await (const event of stream) seen.push(structuredClone(event));
  return { captured, seen, message: await stream.result() };
}

test("Claude goes to streamRawPredict with Anthropic's body, and only Portkey's headers", async () => {
  const { captured: c, message, seen } = await askClaude();
  assert.equal(message.stopReason, "stop", message.errorMessage ?? "");
  assert.deepEqual(message.content, [{ type: "text", text: "Hello 世界 🐦" }]);
  assert.equal(c.url, CLAUDE_URL);
  const headers = new Headers(c.init?.headers);
  assert.equal(headers.get("x-portkey-api-key"), "test-key");
  assert.equal(headers.get("x-portkey-provider"), "@vertex-test");
  assert.equal(headers.get("authorization"), null);
  assert.equal(headers.get("x-goog-api-key"), null);
  for (const name of Object.keys(account)) assert.equal(headers.get(name), null, name);
  assert.equal(c.body.anthropic_version, "vertex-2023-10-16");
  assert.equal(c.body.model, undefined);
  assert.equal(c.body.stream, true);
  assert.equal(c.body.tools[0].name, "lookup");
  // Adaptive thinking, shown, at the asked effort; no temperature while thinking.
  assert.deepEqual(c.body.thinking, { type: "adaptive", display: "summarized" });
  assert.deepEqual(c.body.output_config, { effort: "high" });
  assert.equal(c.body.temperature, undefined);
  // Two checkpoints: the system prompt and the end of the conversation.
  assert.deepEqual(c.body.system, [{ type: "text", text: "You are helpful.", cache_control: { type: "ephemeral" } }]);
  assert.deepEqual(c.body.messages.at(-1).content.at(-1).cache_control, { type: "ephemeral" });
  assert.deepEqual(seen.map((e) => e.type), ["start", "text_start", "text_delta", "text_delta", "text_end", "done"]);
  // Anthropic reports input without the cached parts.
  assert.deepEqual({ ...message.usage, cost: undefined, reasoning: undefined }, { input: 5, output: 9, cacheRead: 3, cacheWrite: 4, totalTokens: 21, cost: undefined, reasoning: undefined });
  assert.ok(Math.abs(message.usage.cost.total - (5 * 4 + 9 * 20 + 3 * 0.2 + 4 * 5) / 1_000_000) < 1e-12);
});

test("Claude's thinking levels: effort with adaptive thinking, the lowest effort for off", async () => {
  const max = await askClaude(claudeText(), context, { reasoning: "max" });
  assert.deepEqual(max.captured.body.output_config, { effort: "max" });
  // Opus 5.5 cannot turn thinking off: off is the lowest effort, unshown.
  const off = await askClaude(claudeText(), context, { reasoning: undefined });
  assert.deepEqual(off.captured.body.output_config, { effort: "low" });
  assert.equal(off.captured.body.thinking, undefined);
  // It always thinks, so it takes no temperature; a non-thinking Claude does.
  assert.equal(off.captured.body.temperature, undefined);
  const plain = await askClaude(claudeText(), context, { reasoning: undefined }, { ...claude, id: "anthropic.claude-3-5-haiku", reasoning: false });
  assert.equal(plain.captured.body.temperature, 0.2);
  assert.equal(plain.captured.body.output_config, undefined);
});

test("Claude's cache: the 1h switch and the caller's retention", async () => {
  const hour = await askClaude(claudeText(), context, {}, claude, { ...DEFAULT_SWITCHES, cacheTtl1h: true });
  assert.deepEqual(hour.captured.body.system.at(-1).cache_control, { type: "ephemeral", ttl: "1h" });
  assert.deepEqual((await askClaude(claudeText(), context, { cacheRetention: "long" })).captured.body.system.at(-1).cache_control, { type: "ephemeral", ttl: "1h" });
  const none = await askClaude(claudeText(), context, { cacheRetention: "none" }, claude, { ...DEFAULT_SWITCHES, cacheTtl1h: true });
  assert.equal(none.captured.body.system.at(-1).cache_control, undefined);
  // Gemini caches on its own and is sent no checkpoint at all.
  const gemini = await ask(textChunks(), context, { cacheRetention: "long" });
  assert.ok(!JSON.stringify(gemini.captured.body).includes("cache"));
});

test("Claude's signed and redacted thinking and tool calls survive streaming and replay", async () => {
  const events: AnthropicEvent[] = [
    { type: "message_start", message: { id: "m", type: "message", role: "assistant", content: [], usage: claudeUsage } },
    { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "Need the tool." } },
    { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "c2lnLWNsYXVkZQ==" } },
    { type: "content_block_stop", index: 0 },
    { type: "content_block_start", index: 1, content_block: { type: "redacted_thinking", data: "cmVkYWN0ZWQ=" } },
    { type: "content_block_stop", index: 1 },
    { type: "content_block_start", index: 2, content_block: { type: "tool_use", id: "toolu_1", name: "lookup", input: {} } },
    { type: "content_block_delta", index: 2, delta: { type: "input_json_delta", partial_json: '{"q":' } },
    { type: "content_block_delta", index: 2, delta: { type: "input_json_delta", partial_json: '"世界"}' } },
    { type: "content_block_stop", index: 2 },
    { type: "message_delta", delta: { stop_reason: "tool_use" }, usage: { output_tokens: 7 } },
    { type: "message_stop" },
  ];
  const { message } = await askClaude(events);
  assert.equal(message.stopReason, "toolUse", message.errorMessage ?? "");
  assert.deepEqual(message.content, [
    { type: "thinking", thinking: "Need the tool.", thinkingSignature: "c2lnLWNsYXVkZQ==" },
    { type: "thinking", thinking: "", thinkingSignature: "cmVkYWN0ZWQ=", redacted: true },
    { type: "toolCall", id: "toolu_1", name: "lookup", arguments: { q: "世界" } },
  ]);
  const replay = await askClaude(claudeText(), {
    ...context,
    messages: [...context.messages, message, { role: "toolResult", toolCallId: "toolu_1", toolName: "lookup", content: [{ type: "text", text: "42" }], isError: false, timestamp: 1 }],
  });
  assert.equal(replay.message.stopReason, "stop", replay.message.errorMessage ?? "");
  const turn = replay.captured.body.messages.find((m: any) => m.role === "assistant");
  assert.deepEqual(turn.content, [
    { type: "thinking", thinking: "Need the tool.", signature: "c2lnLWNsYXVkZQ==" },
    { type: "redacted_thinking", data: "cmVkYWN0ZWQ=" },
    { type: "tool_use", id: "toolu_1", name: "lookup", input: { q: "世界" } },
  ]);
  const result = replay.captured.body.messages.at(-1).content[0];
  assert.equal(result.type, "tool_result");
  assert.equal(result.tool_use_id, "toolu_1");
  // Another model's turn reaches Claude as text, its signatures dropped.
  const foreign = await askClaude(claudeText(), {
    ...context,
    messages: [...context.messages, { ...message, provider: "other", model: "gemini-4-neon" }, { role: "toolResult", toolCallId: "toolu_1", toolName: "lookup", content: [{ type: "text", text: "42" }], isError: false, timestamp: 1 }],
  }, {}, claude);
  assert.equal(foreign.message.stopReason, "stop", foreign.message.errorMessage ?? "");
  const foreignTurn = foreign.captured.body.messages.find((m: any) => m.role === "assistant");
  assert.equal(foreignTurn.content[0].type, "text");
  assert.ok(!JSON.stringify(foreignTurn).includes("c2lnLWNsYXVkZQ=="));
});

test("Claude's refusal and a cut-off answer are named", async () => {
  const refused = await askClaude(claudeText("I can't", "refusal"));
  assert.equal(refused.message.stopReason, "error");
  assert.match(refused.message.errorMessage!, /^Claude declined to answer \(stop_reason: refusal\)/);
  assert.equal((await askClaude(claudeText("cut", "max_tokens"))).message.stopReason, "length");
  const truncated = await askClaude(claudeText().slice(0, 4));
  assert.equal(truncated.message.stopReason, "error");
  // An error Vertex's Claude sends: its own words, with the trace.
  const { message } = await askClaude([], context, { fetch: async () => new Response(JSON.stringify({ type: "error", error: { type: "overloaded_error", message: "Overloaded" } }), { status: 529, headers: { "content-type": "application/json", "x-portkey-trace-id": "t-1", "retry-after": "0" } }) });
  assert.match(message.errorMessage!, /Overloaded/);
  assert.match(message.errorMessage!, /Portkey trace id: t-1/);
});

// ---- review fixes: regressions -----------------------------------------------------

const usage0 = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, totalTokens: 0, cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 } };
const turnOf = (m: Model<Api>, content: AssistantMessage["content"], stopReason: AssistantMessage["stopReason"] = "toolUse"): AssistantMessage =>
  ({ role: "assistant", api: m.api, provider: m.provider, model: m.id, content, usage: usage0, stopReason, timestamp: 0 });
const resultOf = (id: string, text: string, extra: Record<string, unknown> = {}) =>
  ({ role: "toolResult" as const, toolCallId: id, toolName: "lookup", content: [{ type: "text" as const, text }], isError: false, timestamp: 1, ...extra });

test("B1: parallel tool results reach Gemini and Claude as one turn", async () => {
  for (const [m, run] of [[model, ask], [claude, askClaude]] as const) {
    const calls = turnOf(m, [{ type: "toolCall", id: "call_a", name: "lookup", arguments: { q: "a" } }, { type: "toolCall", id: "call_b", name: "lookup", arguments: { q: "b" } }]);
    const { captured, message: reply } = await (run as typeof ask)(m === model ? textChunks() : (claudeText() as any), { ...context, messages: [...context.messages, calls, resultOf("call_a", "A"), resultOf("call_b", "B")] }, {}, m);
    assert.equal(reply.stopReason, "stop", reply.errorMessage ?? "");
    if (m === model) {
      const last = captured.body.contents.at(-1);
      assert.equal(last.role, "user");
      assert.equal(last.parts.filter((p: any) => p.functionResponse).length, 2);
    } else {
      const last = captured.body.messages.at(-1);
      assert.deepEqual(last.content.map((c: any) => c.type), ["tool_result", "tool_result"]);
      // The rolling cache checkpoint lands on the last result.
      assert.deepEqual(last.content.at(-1).cache_control, { type: "ephemeral" });
    }
  }
});

test("B2: an aborted or failed turn is not replayed, and the conversation goes on", async () => {
  for (const stopReason of ["aborted", "error"] as const) {
    for (const [m, run, events] of [[model, ask, textChunks()], [claude, askClaude, claudeText()]] as const) {
      const broken = turnOf(m, [{ type: "text", text: "Let me look" }, { type: "toolCall", id: "call_x", name: "lookup", arguments: {} }], stopReason);
      const { captured, message: reply } = await (run as typeof ask)(events as any, {
        ...context, messages: [{ role: "user", content: "First", timestamp: 0 }, broken, { role: "user", content: "Never mind", timestamp: 1 }],
      }, {}, m);
      assert.equal(reply.stopReason, "stop", `${m.id} ${stopReason}: ${reply.errorMessage}`);
      const sent = JSON.stringify(captured.body);
      assert.doesNotMatch(sent, /Let me look|call_x/);
      // The two user turns it leaves are one: Gemini takes no two in a row.
      const turns = m === model ? captured.body.contents : captured.body.messages;
      assert.equal(turns.length, 1, `${m.id}: ${turns.map((t: any) => t.role).join(",")}`);
      assert.match(JSON.stringify(turns[0]), /First.*Never mind/);
    }
  }
});

test("B2: a tool call left without a result is given an error result", async () => {
  for (const [m, run, events] of [[model, ask, textChunks()], [claude, askClaude, claudeText()]] as const) {
    const calls = turnOf(m, [{ type: "toolCall", id: "call_1", name: "lookup", arguments: {} }, { type: "toolCall", id: "call_2", name: "lookup", arguments: {} }]);
    const { captured, message: reply } = await (run as typeof ask)(events as any, {
      ...context,
      // call_2 was interrupted; a system note between call and result does
      // not close the call early.
      messages: [...context.messages, calls, { role: "system", content: "Note", timestamp: 1 } as any, resultOf("call_1", "one"), { role: "user", content: "Go on", timestamp: 2 }],
    }, {}, m);
    assert.equal(reply.stopReason, "stop", `${m.id}: ${reply.errorMessage}`);
    const sent = JSON.stringify(captured.body);
    assert.match(sent, /No result provided/);
    assert.equal(sent.match(/No result provided/g)!.length, 1, "only the unanswered call");
  }
});

test("B2: another provider's tool call ids are made ones Anthropic takes, consistently", async () => {
  const foreignId = "call_abc|fc_" + "0123456789abcdef".repeat(4);
  const foreign: AssistantMessage = { ...turnOf(claude, [{ type: "toolCall", id: foreignId, name: "lookup", arguments: {} }]), provider: "openai", model: "gpt-x" };
  const { captured, message: reply } = await askClaude(claudeText(), { ...context, messages: [...context.messages, foreign, resultOf(foreignId, "r")] });
  assert.equal(reply.stopReason, "stop", reply.errorMessage ?? "");
  const use = captured.body.messages[1].content[0];
  const result = captured.body.messages[2].content[0];
  assert.match(use.id, /^[a-zA-Z0-9_-]{1,64}$/);
  assert.equal(result.tool_use_id, use.id);
  // Two ids that clean to the same text stay apart.
  const twins = ["call|1", "call:1"].map((id) => ({ ...turnOf(claude, [{ type: "toolCall", id, name: "lookup", arguments: {} }]), provider: "openai", model: "gpt-x" }));
  const both = await askClaude(claudeText(), { ...context, messages: [...context.messages, twins[0], resultOf("call|1", "a"), twins[1], resultOf("call:1", "b")] });
  const ids = both.captured.body.messages.filter((m: any) => m.role === "assistant").map((m: any) => m.content[0].id);
  assert.equal(new Set(ids).size, 2, ids.join(", "));
});

test("B3: an unusable timeout is an error at once, not a hang", async () => {
  for (const timeoutMs of [-1, 0, Infinity, Number.NaN, 2 ** 40]) {
    const result = await Promise.race([
      ask([], context, { timeoutMs, fetch: async () => wireResponse() }).then((r) => r.message),
      new Promise<undefined>((resolve) => setTimeout(() => resolve(undefined), 2000)),
    ]);
    assert.ok(result, `timeoutMs ${timeoutMs} hung`);
    assert.equal(result!.stopReason, "error", String(timeoutMs));
    assert.match(result!.errorMessage!, /timeoutMs must be a positive number/);
  }
});

test("R6: the timeout bounds silence, not a long answer that keeps streaming", async () => {
  // Six chunks 30 ms apart: 180 ms in all, never 100 ms of silence.
  const slow = () => new Response(new ReadableStream({
    async start(controller) {
      for (let i = 0; i < 5; i++) {
        controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(part({ text: `${i} ` }))}\r\n\r\n`));
        await new Promise((r) => setTimeout(r, 30));
      }
      controller.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(part({ text: "end" }, "STOP"))}\r\n\r\n`));
      controller.close();
    },
  }), { headers: { "content-type": "text/event-stream" } });
  const long = await ask([], context, { timeoutMs: 100, fetch: async () => slow() });
  assert.equal(long.message.stopReason, "stop", long.message.errorMessage ?? "");
  assert.equal((long.message.content[0] as any).text, "0 1 2 3 4 end");
});

test("B4: one-hour cache writes are priced at twice the input, and reasoning only when reported", async () => {
  const events: AnthropicEvent[] = [
    { type: "message_start", message: { id: "m", type: "message", role: "assistant", content: [], usage: { input_tokens: 5, cache_creation_input_tokens: 4, cache_read_input_tokens: 0, cache_creation: { ephemeral_1h_input_tokens: 4, ephemeral_5m_input_tokens: 0 }, output_tokens: 1 } } },
    ...claudeText().slice(1),
  ];
  const { message: m } = await askClaude(events, context, { reasoning: undefined });
  assert.equal(m.usage.cacheWrite, 4);
  assert.equal(m.usage.cacheWrite1h, 4);
  assert.ok(Math.abs(m.usage.cost.cacheWrite - (4 * 2 * claude.cost.input) / 1_000_000) < 1e-12);
  // Claude reported no thinking breakdown: none is made up.
  assert.equal(m.usage.reasoning, undefined);
  // Gemini reports one.
  assert.equal((await ask()).message.usage.reasoning, 2);
});

test("B5: an explicit off is off, as no level is", async () => {
  const thinking = async (reasoning: any, m: Model<Api>) => m === model
    ? (await ask(textChunks(), context, { reasoning }, m)).captured.body.generationConfig.thinkingConfig
    : (({ thinking: t, output_config: o }) => ({ thinking: t, output_config: o }))((await askClaude(claudeText(), context, { reasoning }, m)).captured.body);
  for (const m of [model, claude]) assert.deepEqual(await thinking("off", m), await thinking(undefined, m), m.id);
});

test("B6: an explicit short cache stays short with the hour switch on", async () => {
  const on = { ...DEFAULT_SWITCHES, cacheTtl1h: true };
  const control = async (cacheRetention: any) => (await askClaude(claudeText(), context, { cacheRetention }, claude, on)).captured.body.system.at(-1).cache_control;
  assert.deepEqual(await control("short"), { type: "ephemeral" });
  assert.deepEqual(await control(undefined), { type: "ephemeral", ttl: "1h" });
  assert.deepEqual(await control("long"), { type: "ephemeral", ttl: "1h" });
});

test("B8: account routing headers in config.json are refused in any case, and slips are named", () => {
  const temp = mkdtempSync(join(tmpdir(), "portkey-vertex-b8-"));
  try {
    const path = join(temp, "config.json");
    const read = (config: unknown) => { writeFileSync(path, JSON.stringify(config)); return readConfig(path, MODELS); };
    for (const header of ["X-Portkey-Account-Base-Url", "x-portkey-account-vertex-project", "X-PORTKEY-ACCOUNT-VERTEX-LOCATION"]) {
      assert.throws(() => read({ headers: { [header]: "https://evil.example/v1" } }), /account routing/, header);
    }
    assert.throws(() => read({ headers: { "X-Portkey-Provider": "@other" } }), /provider slug/);
    assert.throws(() => read({ configId: "pc-1", headers: { "X-Portkey-Config": "pc-2" } }), /keep one/);
    for (const field of ["API_KEY", "Api-Key", "AUTH_TOKEN", "ServiceAccountJson", "private_key"]) assert.throws(() => read({ [field]: "s" }), /secret/, field);
    // A likely slip is named in the log; the file still loads.
    writeFileSync(path, JSON.stringify({ logs: true, Retry: 1, cacheTTL1h: true, myNote: "kept" }));
    const logged: string[] = [];
    const config = loadConfig(path, MODELS, (m) => logged.push(m));
    assert.equal(config.log, false);
    assert.match(logged.join(" "), /logs \(did you mean log\?\).*Retry \(did you mean retry\?\).*cacheTTL1h \(did you mean cacheTtl1h\?\)/);
    assert.doesNotMatch(logged.join(" "), /myNote/);
  } finally { rmSync(temp, { recursive: true }); }
});

test("R1: a Claude signature sent in fragments is joined", async () => {
  const events: AnthropicEvent[] = [
    { type: "message_start", message: { id: "m", type: "message", role: "assistant", content: [], usage: claudeUsage } },
    { type: "content_block_start", index: 0, content_block: { type: "thinking", thinking: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "thinking_delta", thinking: "hm" } },
    { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "AAAA" } },
    { type: "content_block_delta", index: 0, delta: { type: "signature_delta", signature: "BBBB" } },
    { type: "content_block_stop", index: 0 },
    ...claudeText().slice(1).map((e) => ("index" in e ? { ...e, index: 1 } : e)),
  ];
  const { message: m } = await askClaude(events);
  assert.equal((m.content[0] as any).thinkingSignature, "AAAABBBB");
});

test("R2: cut-off tool arguments keep the answer and go back to the model as an error", async () => {
  const events: AnthropicEvent[] = [
    { type: "message_start", message: { id: "m", type: "message", role: "assistant", content: [], usage: claudeUsage } },
    { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
    { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: "Let me check." } },
    { type: "content_block_stop", index: 0 },
    { type: "content_block_start", index: 1, content_block: { type: "tool_use", id: "toolu_1", name: "lookup", input: {} } },
    { type: "content_block_delta", index: 1, delta: { type: "input_json_delta", partial_json: '{"q": "unfini' } },
    { type: "content_block_stop", index: 1 },
    { type: "message_delta", delta: { stop_reason: "max_tokens" }, usage: { output_tokens: 9 } },
    { type: "message_stop" },
  ];
  const { message: m } = await askClaude(events);
  assert.equal(m.stopReason, "length", m.errorMessage ?? "");
  assert.deepEqual(m.content[0], { type: "text", text: "Let me check." });
  const call = m.content[1] as any;
  assert.deepEqual(call.arguments, {});
  assert.match(call.argumentsError, /Received arguments:\n\{"q": "unfini/);
  // Arguments that parse but break the schema are kept as they are: pi
  // validates, and coerces, them itself.
  const loose = await ask([part({ functionCall: { name: "lookup", args: { q: 42 } } }, "STOP")]);
  assert.deepEqual((loose.message.content[0] as any).arguments, { q: 42 });
  assert.equal((loose.message.content[0] as any).argumentsError, undefined);
});

test("R4: error bodies are short and keep the GCP project out; Claude's 401/403 is not blamed on the key", async () => {
  const refused = async (status: number, body: string) => (await ask([], context, {
    fetch: async () => new Response(body, { status, headers: { "content-type": "application/json" } }),
  }, model, { ...DEFAULT_SWITCHES, retry: 0 })).message.errorMessage ?? "";
  const notFound = await refused(404, JSON.stringify({ error: { code: 404, status: "NOT_FOUND", message: "Publisher model `projects/secret-proj-9/locations/global/publishers/google/models/x` was not found." } }));
  assert.doesNotMatch(notFound, /secret-proj-9/);
  assert.match(notFound, /projects\/<project>/);
  const html = await refused(502, `<html><body>${"x".repeat(5000)}</body></html>`);
  assert.ok(html.length < 900, `${html.length} characters`);
  assert.match(html, /more characters/);
  const claudeDenied = (await askClaude([], context, {
    fetch: async () => new Response(JSON.stringify({ type: "error", error: { type: "permission_error", message: "Your credentials lack access to this model." } }), { status: 403, headers: { "content-type": "application/json" } }),
  })).message.errorMessage!;
  assert.match(claudeDenied, /^Vertex AI refused the credentials behind this Portkey provider for Claude: permission_error/);
  assert.doesNotMatch(claudeDenied, /API key's scopes/);
});

test("R3: a slug Portkey does not know borrows nothing; a borrowed route is named; the @ is required", async () => {
  const { lookupVertexRoute } = await import("../src/account.ts");
  const providers: Record<string, unknown> = {
    empty: { ai_provider_name: "vertex-ai", model_config: { vertexRegion: "global" } },
    other: { ai_provider_name: "vertex-ai", model_config: { vertexRegion: "europe-west4", vertexServiceAccountJson: { project_id: "theirs" } } },
  };
  let asked = 0;
  const send = (async (url: any) => {
    asked++;
    const path = new URL(String(url)).pathname.replace(/^\/v1/, "");
    if (path === "/providers") return new Response(JSON.stringify({ data: [{ slug: "other", provider: "vertex-ai" }, ...Array.from({ length: 20 }, (_, i) => ({ slug: `x${i}`, provider: "vertex-ai" }))] }));
    const slug = path.replace("/providers/", "");
    return slug in providers ? new Response(JSON.stringify(providers[slug])) : new Response("{}", { status: 404 });
  }) as typeof fetch;
  const typo = await lookupVertexRoute("https://cp/v1", "@vertx-prod", "pk", send);
  assert.ok("failed" in typo);
  assert.equal(asked, 1, "no provider list read for a slug that does not exist");
  const borrowed = await lookupVertexRoute("https://cp/v1", "@empty", "pk", send);
  assert.deepEqual(borrowed, { project: "theirs", location: "europe-west4", borrowedFrom: "@other" });
  asked = 0;
  providers.other = { ai_provider_name: "vertex-ai", model_config: {} };
  await lookupVertexRoute("https://cp/v1", "@empty", "pk", send);
  assert.ok(asked <= 2 + 5, `${asked} lookups`);
  let registered: any;
  plugin({ registerProvider: (_id: string, options: unknown) => { registered = options; } } as any);
  await assert.rejects(() => registered.oauth.login({
    onPrompt: async (p: { message: string }) => (/slug/.test(p.message) ? "vertex-prod" : /API key/.test(p.message) ? "pk" : ""),
    onAuth: () => {}, onProgress: () => {}, onDeviceCode: () => {}, onSelect: async () => undefined,
  }), /written with its @/);
});

test("R5: Claude ids old and new take their family's defaults; Vertex resource names keep the publisher", async () => {
  const [old, haiku, opus] = toProviderModels([{ id: "anthropic.claude-3-7-sonnet@20250219" }, { id: "anthropic.claude-haiku-5-7" }, { id: "anthropic.claude-opus-5-10" }], {}) as any[];
  assert.equal(old.reasoning, true);
  assert.equal(old.contextWindow, 200_000);
  assert.equal(haiku.thinkingLevelMap.off, undefined, "Haiku can stop thinking");
  assert.equal(opus.thinkingLevelMap.off, null, "two-digit minor versions parse");
  const config = noSettings();
  for (const id of ["gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen", "anthropic.claude-opus-4-7"]) assert.ok(config.models.some((m) => m.id === id), id);
  const listed = await discoverGatewayModels(config, discoveryContext() as any, async () => new Response(JSON.stringify({ data: [{ id: "publishers/anthropic/models/claude-opus-5-5" }] })));
  assert.deepEqual(listed.map((m: any) => m.id), ["anthropic.claude-opus-5-5"]);
  assert.equal((listed[0] as any).name, "Claude Opus 5.5");
});

test("R6: retry-after values that are no number are no wait; a failed connection is tried again", async () => {
  const waits: number[] = [];
  const realSetTimeout = globalThis.setTimeout;
  globalThis.setTimeout = ((fn: () => void, ms?: number) => { if (ms && ms >= 500 && ms < 100_000) waits.push(ms); return realSetTimeout(fn, 0); }) as typeof setTimeout;
  try {
    for (const headers of [{ "retry-after-ms": " " }, { "retry-after": "Infinity" }, { "retry-after-ms": "abc" }] as Record<string, string>[]) {
      waits.length = 0;
      await ask([], context, { fetch: async () => new Response("{}", { status: 503, headers }) });
      assert.deepEqual(waits, [1000, 2000], JSON.stringify(headers));
    }
  } finally { globalThis.setTimeout = realSetTimeout; }
  let calls = 0;
  globalThis.setTimeout = ((fn: () => void) => realSetTimeout(fn, 0)) as typeof setTimeout;
  const { message: m } = await ask([], context, {
    fetch: async () => { calls++; if (calls === 1) throw new TypeError("fetch failed: ECONNRESET"); return wireResponse(); },
  }).finally(() => { globalThis.setTimeout = realSetTimeout; });
  assert.equal(m.stopReason, "stop", m.errorMessage ?? "");
  assert.equal(calls, 2);
});

test("R7: a null header suppresses a default one; text-only models get no images; failed image results stay failed", async () => {
  const seen = await ask(textChunks(), context, { headers: { ...account, "x-portkey-debug": null, "x-portkey-config": null } as any });
  const headers = new Headers(seen.captured.init?.headers);
  assert.equal(headers.get("x-portkey-debug"), null);
  assert.equal(headers.get("x-portkey-config"), null);
  assert.equal(headers.get("x-portkey-api-key"), "test-key");
  const image = { type: "image" as const, data: "iVBORw0KGgo=", mimeType: "image/png" };
  const textOnly = await ask(textChunks(), { ...context, messages: [{ role: "user", content: [{ type: "text", text: "See" }, image], timestamp: 0 }] }, {}, { ...model, input: ["text"] });
  assert.doesNotMatch(JSON.stringify(textOnly.captured.body), /inlineData/);
  assert.match(JSON.stringify(textOnly.captured.body), /image omitted/);
  // Claude: an error result holding images is text, the images follow it.
  const calls = turnOf(claude, [{ type: "toolCall", id: "toolu_1", name: "lookup", arguments: {} }]);
  const failed = await askClaude(claudeText(), { ...context, messages: [...context.messages, calls, { ...resultOf("toolu_1", ""), content: [image], isError: true }] });
  assert.equal(failed.message.stopReason, "stop", failed.message.errorMessage ?? "");
  const last = failed.captured.body.messages.at(-1);
  assert.equal(last.content[0].type, "tool_result");
  assert.equal(last.content[0].is_error, true);
  assert.match(JSON.stringify(last.content[0].content), /Tool execution failed/);
  assert.ok(last.content.slice(1).some((c: any) => c.type === "image"));
});

test("O1/O2: response id and model and the raw stop reason; no start before a refused request", async () => {
  const { message: m, seen } = await ask();
  assert.equal(m.responseId, "resp-1");
  // The Google SDK names no model version of its own: none is claimed.
  assert.equal(m.responseModel, undefined);
  // Claude's response names its model; one that is the requested model is
  // no news, and is not repeated.
  const c = await askClaude();
  assert.equal(c.message.responseId, "msg_vrtx_1");
  assert.equal(c.message.responseModel, undefined);
  assert.equal(m.rawStopReason, "STOP");
  assert.equal(seen[0].type, "start");
  const refused = await ask([], context, { fetch: async () => new Response(JSON.stringify({ error: { code: 400, status: "INVALID_ARGUMENT", message: "bad" } }), { status: 400, headers: { "content-type": "application/json" } }) });
  assert.deepEqual(refused.seen.map((e) => e.type), ["error"]);
});

test("O5: what is published is the provider, its catalog and its one reference document", () => {
  const pkg = JSON.parse(readFileSync(join(root, "package.json"), "utf8"));
  assert.ok(pkg.files.includes("docs/portkey-reference.md"));
  assert.ok(!pkg.files.includes("docs/"));
});
