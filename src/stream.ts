// One request: the Vertex Gemini SDK's stream, as pi's assistant message events.
import { createVertex } from "@ai-sdk/google-vertex/edge";
import { createVertexAnthropic } from "@ai-sdk/google-vertex/anthropic/edge";
import { streamText, type FinishReason, type LanguageModelUsage } from "ai";
import {
  calculateCost,
  createAssistantMessageEventStream,
  getCurrentSystemPrompt,
  getCurrentTools,
  ToolCallArgumentsStream,
  type Api,
  type AssistantMessage,
  type AssistantMessageEventStream,
  type Model,
  type ProviderHeaders,
  type SimpleStreamOptions,
  type StopReason,
  type TextContent,
  type ThinkingContent,
  type ToolCall,
  type TranscriptContext,
} from "@earendil-works/pi-ai";
import {
  BASE_URL_ENV,
  BASE_URL_HEADER,
  LOCATION_ENV,
  LOCATION_HEADER,
  PROJECT_ENV,
  PROJECT_HEADER,
  resolveTemplateHeaders,
  withoutCouriers,
} from "./account.ts";
import { DEFAULT_SWITCHES, type PortkeyConfig } from "./config.ts";
import {
  ANTHROPIC_OPTIONS,
  cacheControlFor,
  convertMessages,
  convertTools,
  familyOf,
  VERTEX_OPTIONS,
  vertexModelId,
  vertexReasoning,
  type Family,
} from "./convert.ts";
import { finishErrorMessage, formatError, requestRefusal, type VertexFinishDetails } from "./errors.ts";

type Switches = Pick<PortkeyConfig, "log" | "retry" | "cacheTtl1h">;

interface StreamBlockState {
  contentIndex: number;
  ended: boolean;
}

interface ToolBlockState extends StreamBlockState {
  /** Incremental parser for streaming tool arguments; removed when the call ends. */
  arguments?: ToolCallArgumentsStream;
}

// Where the SDK sends a request through Portkey's passthrough route.
//
// The gateway answers `{gateway}/v1/*` by dropping the first `/v1` and
// sending the rest to the region host of the saved Vertex provider
// (https://{location}-aiplatform.googleapis.com, or aiplatform.googleapis.com
// for global). So the Vertex path goes after the gateway's /v1, with its own
// version, and each SDK adds the model and method:
// - Gemini: …/v1beta1/projects/{p}/locations/{l}/publishers/google
//   + /models/{id}:streamGenerateContent?alt=sse (Portkey documents this
//   route for Google's GenAI SDK). v1beta1 is the SDK's own version.
// - Claude: …/v1/projects/{p}/locations/{l}/publishers/anthropic/models
//   + /{id}:streamRawPredict, Anthropic's Messages body as Vertex takes it.
//   generateContent refuses Claude ("not servable").
export function vertexBaseUrl(gateway: string, project: string, location: string, family: Family = "gemini"): string {
  const root = `${gateway.replace(/\/+$/, "")}/${family === "claude" ? "v1" : "v1beta1"}/projects/${encodeURIComponent(project)}/locations/${encodeURIComponent(location)}`;
  return family === "claude" ? `${root}/publishers/anthropic/models` : `${root}/publishers/google`;
}

// Neither SDK is to authenticate to Google: Google's credentials are
// Portkey's, saved on the provider. The Gemini SDK runs in Vertex's
// "express mode" so it goes looking for no credentials of its own, and puts
// a placeholder in x-goog-api-key; the Claude SDK is given a token
// generator that makes a placeholder Bearer. Both headers are taken off in
// fetch: nothing but Portkey's headers leave this machine.
const PLACEHOLDER = "portkey-gateway";
const DROPPED_HEADERS = new Set(["x-goog-api-key", "authorization"]);

// What reaches the gateway with every request. Only x-portkey-api-key
// carries the key, and no Authorization header is sent at all. On the
// passthrough route the open-source gateway forwards a client's own headers
// to Google over the ones it set from the saved provider
// (constructRequestHeaders), so an Authorization from here could replace the
// Google token Portkey mints from the service account, and would hand the
// Portkey key to Google besides. Portkey's managed gateway is not known to
// do that (its GenAI SDK example sends a dummy token), but nothing here
// needs one, so none is sent.
function providerHeaders(portkeyApiKey: string, configured: Record<string, string>): Record<string, string> {
  return { ...configured, "x-portkey-api-key": portkeyApiKey };
}

// x-portkey-debug decides whether Portkey stores a request's content. False
// only drops the request and response bodies; tokens, cost and latency are
// kept. A header of the same name in the config wins over the switch.
function switchHeaders(switches: Pick<PortkeyConfig, "log">, configured: Record<string, string>): Record<string, string> {
  const has = (name: string) => Object.keys(configured).some((key) => key.toLowerCase() === name);
  return !switches.log && !has("x-portkey-debug") ? { "x-portkey-debug": "false" } : {};
}

// A failure worth sending again as it was: rate limited (429, Vertex's
// RESOURCE_EXHAUSTED), timed out (408) or the upstream failing (5xx).
function retryable(status: number): boolean {
  return status === 429 || status === 408 || status >= 500;
}

// How long to wait before the next try: what the reply asks for when it
// says, else 1s doubled each time (1s, 2s, 4s…). null when the wait it asks
// for is a minute or more, or would take the waiting past a minute in all.
const RETRY_WAIT_CAP_MS = 60_000;
function retryWait(response: Response, attempt: number, waited: number): number | null {
  const ms = response.headers.get("retry-after-ms");
  const after = response.headers.get("retry-after");
  let asked: number | undefined;
  if (ms && !Number.isNaN(Number(ms))) asked = Number(ms);
  else if (after) {
    const seconds = Number(after);
    asked = Number.isNaN(seconds) ? Date.parse(after) - Date.now() : seconds * 1000;
    if (Number.isNaN(asked)) asked = undefined;
  }
  const wait = asked !== undefined ? Math.max(0, asked) : 1000 * 2 ** attempt;
  if (wait >= RETRY_WAIT_CAP_MS || waited + wait > RETRY_WAIT_CAP_MS) return null;
  return wait;
}

// Sends a request, and sends it again on the same account while it fails in
// a way that may pass, up to `retries` more times. The last reply is
// returned, success or not, so magpie still sees the final status and its
// Retry-After when every try failed. An abort stops the waiting at once.
async function sendWithRetries(
  send: () => Promise<Response>,
  retries: number,
  signal: AbortSignal | undefined,
): Promise<Response> {
  let waited = 0;
  for (let attempt = 0; ; attempt++) {
    const response = await send();
    if (response.ok || attempt >= retries || !retryable(response.status)) return response;
    const wait = retryWait(response, attempt, waited);
    if (wait === null) return response;
    await response.body?.cancel().catch(() => {});
    waited += wait;
    await new Promise<void>((resolve, reject) => {
      if (signal?.aborted) return reject(signal.reason);
      const timer = setTimeout(() => { signal?.removeEventListener("abort", stop); resolve(); }, wait);
      const stop = () => { clearTimeout(timer); reject(signal!.reason); };
      signal?.addEventListener("abort", stop, { once: true });
    });
  }
}

function firstHeader(headers: ProviderHeaders | Record<string, string> | undefined, name: string): string | undefined {
  if (!headers) return undefined;
  const lower = name.toLowerCase();
  for (const [key, value] of Object.entries(headers)) {
    if (key.toLowerCase() === lower && typeof value === "string" && value) return value;
  }
  return undefined;
}

function mapFinishReason(reason: FinishReason): StopReason {
  switch (reason) {
    case "tool-calls":
      return "toolUse";
    case "length":
      return "length";
    case "stop":
      return "stop";
    // Safety blocks, malformed calls and reasons Gemini gives that name no
    // ending (OTHER, LANGUAGE…) are errors: a filtered or broken response
    // must never look like a complete one.
    default:
      return "error";
  }
}

function updateUsage(output: AssistantMessage, usage: LanguageModelUsage, model: Model<Api>): void {
  // Gemini's cachedContentTokenCount is the part of the prompt read from its
  // implicit (or an explicit) context cache. It reports no cache writes.
  const cacheRead = usage.inputTokenDetails.cacheReadTokens ?? 0;
  const cacheWrite = usage.inputTokenDetails.cacheWriteTokens ?? 0;
  const input = usage.inputTokenDetails.noCacheTokens ?? Math.max(0, (usage.inputTokens ?? 0) - cacheRead - cacheWrite);

  output.usage.input = input;
  // Output includes the thinking tokens (thoughtsTokenCount), as pi counts them.
  output.usage.output = usage.outputTokens ?? 0;
  output.usage.reasoning = usage.outputTokenDetails.reasoningTokens ?? 0;
  output.usage.cacheRead = cacheRead;
  output.usage.cacheWrite = cacheWrite;
  output.usage.totalTokens = input + output.usage.output + cacheRead + cacheWrite;
  calculateCost(model, output.usage);
}

// A part's signature, as the SDK reports it: Gemini's thoughtSignature
// under its metadata names (vertex, googleVertex), Claude's thinking
// signature, or its redacted thinking, under anthropic.
function signatureOf(metadata: unknown): { signature?: string; redacted?: boolean } {
  if (!metadata || typeof metadata !== "object") return {};
  for (const key of [VERTEX_OPTIONS, "googleVertex", "google"]) {
    const signature = ((metadata as Record<string, unknown>)[key] as { thoughtSignature?: unknown } | undefined)?.thoughtSignature;
    if (typeof signature === "string" && signature) return { signature };
  }
  const claude = (metadata as Record<string, unknown>)[ANTHROPIC_OPTIONS] as { signature?: unknown; redactedData?: unknown } | undefined;
  if (typeof claude?.redactedData === "string" && claude.redactedData) return { signature: claude.redactedData, redacted: true };
  if (typeof claude?.signature === "string" && claude.signature) return { signature: claude.signature };
  return {};
}
const thoughtSignatureOf = (metadata: unknown) => signatureOf(metadata).signature;

function finishDetailsOf(metadata: unknown): VertexFinishDetails | undefined {
  if (!metadata || typeof metadata !== "object") return undefined;
  const entry = (metadata as Record<string, unknown>)[VERTEX_OPTIONS] ?? (metadata as Record<string, unknown>).googleVertex;
  return entry && typeof entry === "object" ? (entry as VertexFinishDetails) : undefined;
}

function parseToolInput(input: unknown): ToolCall["arguments"] {
  const parsed: unknown = typeof input === "string" ? JSON.parse(input || "{}") : input ?? {};
  if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
    return parsed as ToolCall["arguments"];
  }
  throw new Error("Portkey returned tool arguments that are not a JSON object");
}

function streamPortkeyVertex(
  model: Model<Api>,
  context: TranscriptContext,
  options: SimpleStreamOptions | undefined,
  configuredHeaders: Record<string, string>,
  switches: Switches,
): AssistantMessageEventStream {
  const stream = createAssistantMessageEventStream();

  void (async () => {
    const output: AssistantMessage = {
      role: "assistant",
      content: [],
      api: model.api,
      provider: model.provider,
      model: model.id,
      usage: {
        input: 0,
        output: 0,
        cacheRead: 0,
        cacheWrite: 0,
        totalTokens: 0,
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
      },
      stopReason: "stop",
      timestamp: Date.now(),
    };
    const textBlocks = new Map<string, StreamBlockState>();
    const reasoningBlocks = new Map<string, StreamBlockState>();
    const toolBlocks = new Map<string, ToolBlockState>();

    // A signature stays with the block it came on; a later delta without one
    // does not take it away.
    const signText = (block: TextContent, metadata: unknown) => {
      const signature = thoughtSignatureOf(metadata);
      if (signature) block.textSignature = signature;
    };
    const signThinking = (block: ThinkingContent, metadata: unknown) => {
      const { signature, redacted } = signatureOf(metadata);
      if (signature) block.thinkingSignature = signature;
      if (redacted) block.redacted = true;
    };

    const ensureTextBlock = (id: string, metadata?: unknown): StreamBlockState => {
      const existing = textBlocks.get(id);
      if (existing) return existing;
      const block: TextContent = { type: "text", text: "" };
      signText(block, metadata);
      const state = { contentIndex: output.content.length, ended: false };
      output.content.push(block);
      textBlocks.set(id, state);
      stream.push({ type: "text_start", contentIndex: state.contentIndex, partial: output });
      return state;
    };

    const ensureReasoningBlock = (id: string, metadata?: unknown): StreamBlockState => {
      const existing = reasoningBlocks.get(id);
      if (existing) return existing;
      const block: ThinkingContent = { type: "thinking", thinking: "" };
      signThinking(block, metadata);
      const state = { contentIndex: output.content.length, ended: false };
      output.content.push(block);
      reasoningBlocks.set(id, state);
      stream.push({ type: "thinking_start", contentIndex: state.contentIndex, partial: output });
      return state;
    };

    const ensureToolBlock = (id: string, name: string, metadata?: unknown): ToolBlockState => {
      const existing = toolBlocks.get(id);
      if (existing) return existing;
      const block: ToolCall = { type: "toolCall", id, name, arguments: {} };
      const signature = thoughtSignatureOf(metadata);
      if (signature) block.thoughtSignature = signature;
      const state = { contentIndex: output.content.length, arguments: new ToolCallArgumentsStream(), ended: false };
      output.content.push(block);
      toolBlocks.set(id, state);
      stream.push({ type: "toolcall_start", contentIndex: state.contentIndex, partial: output });
      return state;
    };

    const timeout = options?.timeoutMs ? AbortSignal.timeout(options.timeoutMs) : undefined;
    let traceId: string | undefined;
    let refusal: string | undefined;
    try {
      const portkeyApiKey = options?.apiKey;
      if (!portkeyApiKey) throw new Error("portkey-vertex: no account is signed in (Providers → Portkey Vertex → sign in)");

      // Per-account routing. pi resolves the provider headers' `$VAR`
      // templates from the account's credential env and passes the result
      // here as options.headers. The couriers among them name the account's
      // gateway, project and location, and are never sent on.
      const env = options?.env;
      const gateway = firstHeader(options?.headers, BASE_URL_HEADER) ?? env?.[BASE_URL_ENV];
      const project = firstHeader(options?.headers, PROJECT_HEADER) ?? env?.[PROJECT_ENV];
      const location = firstHeader(options?.headers, LOCATION_HEADER) ?? env?.[LOCATION_ENV];
      if (!gateway || !project || !location) {
        throw new Error("portkey-vertex: this account carries no gateway, project or location — sign it out and sign in again (Providers → Portkey Vertex)");
      }
      const requestHeaders = withoutCouriers(Object.fromEntries(
        Object.entries(options?.headers ?? {}).filter((entry): entry is [string, string] => typeof entry[1] === "string"),
      ));
      const configured = withoutCouriers(resolveTemplateHeaders(configuredHeaders, env));

      const send = options?.fetch ?? globalThis.fetch;
      const signal = timeout
        ? AbortSignal.any([...(options?.signal ? [options.signal] : []), timeout])
        : options?.signal;
      const family = familyOf(model.id);
      const headers = providerHeaders(portkeyApiKey, { ...configured, ...switchHeaders(switches, configured) });
      const fetchThroughPortkey = async (url: string | URL | Request, init?: RequestInit): Promise<Response> => {
        const sent = new Headers(init?.headers);
        for (const name of DROPPED_HEADERS) sent.delete(name);
        init = { ...init, headers: sent };
        if (options?.onPayload && typeof init.body === "string") {
          const payload: unknown = JSON.parse(init.body);
          const replacement = await options.onPayload(payload, model);
          init = { ...init, body: JSON.stringify(replacement ?? payload) };
        }
        // The body is a string, so it can be sent again as it is.
        const retries = typeof init.body === "string" || init.body == null ? switches.retry : 0;
        const response = await sendWithRetries(() => send(url, init), retries, signal);
        traceId = response.headers.get("x-portkey-trace-id") ?? undefined;
        // A refusal is the gateway's own or Google's: read its body once
        // here, since the SDK only keeps the text of an error it recognises.
        if (!response.ok && response.status !== 429) {
          refusal = requestRefusal(response.status, await response.clone().text());
        }
        await options?.onResponse?.({
          status: response.status,
          headers: Object.fromEntries(response.headers),
        }, model);
        return response;
      };
      const baseURL = vertexBaseUrl(gateway, project, location, family);
      const languageModel = family === "claude"
        ? createVertexAnthropic({ baseURL, headers, fetch: fetchThroughPortkey, generateAuthToken: async () => PLACEHOLDER })(vertexModelId(model.id))
        : createVertex({ apiKey: PLACEHOLDER, baseURL, headers, fetch: fetchThroughPortkey })(model.id);

      const systemPrompt = getCurrentSystemPrompt(context.messages);
      const thinking = vertexReasoning(model, options?.reasoning);
      const cacheControl = cacheControlFor(model, options?.cacheRetention, switches.cacheTtl1h);
      const result = streamText({
        model: languageModel,
        // A SystemModelMessage rather than a plain string, so Claude's can
        // carry a cache checkpoint.
        instructions: systemPrompt
          ? { role: "system", content: systemPrompt, ...(cacheControl ? { providerOptions: cacheControl } : {}) }
          : undefined,
        messages: convertMessages(context.messages, model, cacheControl),
        tools: convertTools(getCurrentTools(context.messages)),
        maxOutputTokens: options?.maxTokens ?? model.maxTokens,
        reasoning: thinking.reasoning,
        providerOptions: thinking.providerOptions,
        // Claude refuses a temperature while it thinks.
        // Opus 5.5 and later always think, so they never take one.
        temperature: family === "claude" && (thinking.reasoning !== "none" || !!thinking.providerOptions) && model.reasoning ? undefined : options?.temperature,
        toolChoice: options?.toolChoice,
        headers: requestHeaders,
        includeRawChunks: !!options?.onProviderStreamEvent,
        abortSignal: signal,
        maxRetries: 0,
        // The host renders finalized errors; suppress the SDK's stack dump.
        onError: () => {},
      });

      stream.push({ type: "start", partial: output });

      let finished = false;
      let finishReason: FinishReason | undefined;
      let rawFinishReason: string | undefined;
      let finishDetails: VertexFinishDetails | undefined;
      for await (const part of result.stream) {
        if (part.type === "raw" && options?.onProviderStreamEvent) {
          try { await options.onProviderStreamEvent(part.rawValue, model); } catch {}
        }
        switch (part.type) {
          case "text-start":
            ensureTextBlock(part.id, part.providerMetadata);
            break;
          case "text-delta": {
            const state = ensureTextBlock(part.id, part.providerMetadata);
            const block = output.content[state.contentIndex];
            if (block.type !== "text") break;
            signText(block, part.providerMetadata);
            if (!part.text) break;
            block.text += part.text;
            stream.push({ type: "text_delta", contentIndex: state.contentIndex, delta: part.text, partial: output });
            break;
          }
          case "text-end": {
            const state = ensureTextBlock(part.id, part.providerMetadata);
            if (state.ended) break;
            state.ended = true;
            const block = output.content[state.contentIndex];
            if (block.type === "text") {
              signText(block, part.providerMetadata);
              stream.push({ type: "text_end", contentIndex: state.contentIndex, content: block.text, partial: output });
            }
            break;
          }
          case "reasoning-start":
            ensureReasoningBlock(part.id, part.providerMetadata);
            break;
          case "reasoning-delta": {
            const state = ensureReasoningBlock(part.id, part.providerMetadata);
            const block = output.content[state.contentIndex];
            if (block.type !== "thinking") break;
            signThinking(block, part.providerMetadata);
            if (!part.text) break;
            block.thinking += part.text;
            stream.push({ type: "thinking_delta", contentIndex: state.contentIndex, delta: part.text, partial: output });
            break;
          }
          case "reasoning-end": {
            const state = ensureReasoningBlock(part.id, part.providerMetadata);
            if (state.ended) break;
            state.ended = true;
            const block = output.content[state.contentIndex];
            if (block.type === "thinking") {
              signThinking(block, part.providerMetadata);
              stream.push({ type: "thinking_end", contentIndex: state.contentIndex, content: block.thinking, partial: output });
            }
            break;
          }
          case "tool-input-start":
            ensureToolBlock(part.id, part.toolName, part.providerMetadata);
            break;
          case "tool-input-delta": {
            const state = toolBlocks.get(part.id);
            if (!state?.arguments) break;
            const block = output.content[state.contentIndex];
            if (block.type !== "toolCall") break;
            block.arguments = state.arguments.append(part.delta);
            stream.push({ type: "toolcall_delta", contentIndex: state.contentIndex, delta: part.delta, partial: output });
            break;
          }
          case "tool-call": {
            // Calls Gemini ran itself (code execution, search) are not pi's
            // to run, and have no place in its transcript.
            if (part.providerExecuted) break;
            const state = ensureToolBlock(part.toolCallId, part.toolName, part.providerMetadata);
            if (state.ended) break;
            state.ended = true;
            const block = output.content[state.contentIndex];
            if (block.type !== "toolCall") break;
            block.arguments = parseToolInput(part.input);
            const signature = thoughtSignatureOf(part.providerMetadata);
            if (signature) block.thoughtSignature = signature;
            delete state.arguments;
            stream.push({ type: "toolcall_end", contentIndex: state.contentIndex, toolCall: block, partial: output });
            break;
          }
          case "finish-step":
            finishDetails = finishDetailsOf(part.providerMetadata);
            break;
          case "finish":
            finished = true;
            finishReason = part.finishReason;
            rawFinishReason = part.rawFinishReason;
            output.stopReason = mapFinishReason(part.finishReason);
            updateUsage(output, part.totalUsage, model);
            break;
          case "abort":
            throw new Error(part.reason || "Request was aborted");
          case "error":
            throw part.error;
          default:
            break;
        }
      }

      if (options?.signal?.aborted) throw new Error("Request was aborted");
      if (timeout?.aborted) throw timeout.reason;
      // "interrupted" is the SDK's word for a stream that ended before
      // Gemini named a finish reason: the connection closed mid-answer.
      if (!finished || finishReason === "interrupted") throw new Error("Portkey stream ended before completion");
      if ([...textBlocks.values(), ...reasoningBlocks.values(), ...toolBlocks.values()].some((block) => !block.ended)) {
        throw new Error("Portkey stream ended with an incomplete content block");
      }
      if (output.stopReason === "error") throw new Error(finishErrorMessage(finishReason, rawFinishReason, finishDetails));

      stream.push({
        type: "done",
        reason: output.stopReason as "stop" | "length" | "toolUse",
        message: output,
      });
      stream.end();
    } catch (error) {
      output.stopReason = options?.signal?.aborted ? "aborted" : "error";
      if (timeout?.aborted && !options?.signal?.aborted) {
        output.errorMessage = `portkey-vertex: the request timed out after ${options!.timeoutMs} ms`;
      } else if (output.stopReason === "error") {
        output.errorMessage = [
          refusal ?? formatError(error),
          traceId ? `Portkey trace id: ${traceId}` : undefined,
        ].filter(Boolean).join(" ");
      } else {
        output.errorMessage = formatError(error);
      }
      stream.push({ type: "error", reason: output.stopReason, error: output });
      stream.end();
    }
  })();

  return stream;
}

export function createPortkeyStream(configuredHeaders: Record<string, string>, switches: Switches = DEFAULT_SWITCHES) {
  return (
    model: Model<Api>,
    context: TranscriptContext,
    options?: SimpleStreamOptions,
  ): AssistantMessageEventStream => streamPortkeyVertex(model, context, options, configuredHeaders, switches);
}
