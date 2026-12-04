// pi's transcript, tools and reasoning settings in AI SDK terms, for the two
// model families Vertex serves through Portkey's passthrough route:
// Gemini (generateContent) and Claude (Anthropic's Messages, rawPredict).
import {
  jsonSchema,
  type AssistantContent,
  type FilePart,
  type ModelMessage,
  type TextPart,
  type ToolSet,
} from "ai";
import {
  clampThinkingLevel,
  type Api,
  type AssistantMessage,
  type ImageContent,
  type Message,
  type Model,
  type SimpleStreamOptions,
  type TextContent,
  type Tool,
  type ToolResultMessage,
} from "@earendil-works/pi-ai";

export type Family = "gemini" | "claude";

// Portkey names Vertex's Claude models by publisher, `anthropic.claude-…`,
// in its Model Catalog; Vertex's own path takes the bare id.
const CLAUDE_PREFIX = "anthropic.";
export function familyOf(modelId: string): Family {
  return modelId.startsWith(CLAUDE_PREFIX) || modelId.startsWith("claude-") ? "claude" : "gemini";
}
export function vertexModelId(modelId: string): string {
  return modelId.startsWith(CLAUDE_PREFIX) ? modelId.slice(CLAUDE_PREFIX.length) : modelId;
}

// The AI SDK reads a Gemini part's options under `vertex` (or
// `googleVertex`), and a Claude part's under `anthropic`.
export const VERTEX_OPTIONS = "vertex";
export const ANTHROPIC_OPTIONS = "anthropic";

// Gemini's thought signatures are bytes (base64 on the wire). One that is
// not base64 came from somewhere else and would make Vertex refuse the turn.
function isThoughtSignature(signature: string | undefined): signature is string {
  return !!signature && signature.length % 4 === 0 && /^[A-Za-z0-9+/]+={0,2}$/.test(signature);
}

// A signature binds a part to the exact model that produced it: both
// families validate it, and refuse one from another model. So it is
// replayed only on the model's own turns; for another's it is dropped and
// its thinking becomes plain text (Gemini 3 tool calls then get the SDK's
// documented skip-validation sentinel instead).
function geminiSigned(signature: string | undefined, own: boolean) {
  return own && isThoughtSignature(signature) ? { providerOptions: { [VERTEX_OPTIONS]: { thoughtSignature: signature } } } : {};
}

function convertUserContent(content: string | Array<TextContent | ImageContent>): string | Array<TextPart | FilePart> {
  if (typeof content === "string") return content;
  return content.map((part) => {
    if (part.type === "text") return { type: "text" as const, text: part.text };
    return { type: "file" as const, data: part.data, mediaType: part.mimeType };
  });
}

function convertToolResultContent(message: ToolResultMessage) {
  const text = message.content
    .filter((part): part is TextContent => part.type === "text")
    .map((part) => part.text)
    .join("\n");
  const images = message.content.filter((part): part is ImageContent => part.type === "image");

  if (images.length === 0) {
    return message.isError
      ? ({ type: "error-text", value: text || "Tool execution failed" } as const)
      : ({ type: "text", value: text } as const);
  }

  // A failed call keeps saying it failed even when it returned only images:
  // the content form has no error flag of its own.
  const said = message.isError ? `Error: ${text || "Tool execution failed"}` : text;
  return {
    type: "content" as const,
    value: [
      ...(said ? [{ type: "text" as const, text: said }] : []),
      ...images.map((image) => ({
        type: "file" as const,
        data: { type: "data" as const, data: image.data },
        mediaType: image.mimeType,
      })),
    ],
  };
}

function convertGeminiAssistant(message: AssistantMessage, own: boolean): AssistantContent {
  const content: AssistantContent = [];
  for (const block of message.content) {
    if (block.type === "text") {
      // Gemini can sign a part whose text is empty and needs it back: such a
      // part is kept, an empty unsigned one is not.
      const signature = geminiSigned(block.textSignature, own);
      if (block.text || "providerOptions" in signature) content.push({ type: "text", text: block.text, ...signature });
    } else if (block.type === "thinking") {
      const signature = geminiSigned(block.thinkingSignature, own);
      if (own) {
        if (block.thinking || "providerOptions" in signature) content.push({ type: "reasoning", text: block.thinking, ...signature });
      } else if (block.thinking) {
        // Another model's reasoning is context, not this model's own thought.
        content.push({ type: "text", text: block.thinking });
      }
    } else if (block.type === "toolCall") {
      content.push({ type: "tool-call", toolCallId: block.id, toolName: block.name, input: block.arguments, ...geminiSigned(block.thoughtSignature, own) });
    }
  }
  return content;
}

function convertClaudeAssistant(message: AssistantMessage, own: boolean): AssistantContent {
  const content: AssistantContent = [];
  for (const block of message.content) {
    if (block.type === "text") {
      if (block.text) content.push({ type: "text", text: block.text });
    } else if (block.type === "thinking") {
      // Claude takes its own thinking back only with its signature, and
      // redacted thinking as the opaque data it came as.
      if (own && block.redacted && block.thinkingSignature) {
        content.push({ type: "reasoning", text: "", providerOptions: { [ANTHROPIC_OPTIONS]: { redactedData: block.thinkingSignature } } });
      } else if (own && block.thinkingSignature) {
        content.push({ type: "reasoning", text: block.thinking, providerOptions: { [ANTHROPIC_OPTIONS]: { signature: block.thinkingSignature } } });
      } else if (block.thinking) {
        content.push({ type: "text", text: block.thinking });
      }
    } else if (block.type === "toolCall") {
      content.push({ type: "tool-call", toolCallId: block.id, toolName: block.name, input: block.arguments });
    }
  }
  return content;
}

// Claude only caches at explicit checkpoints. Two are used: the system
// prompt (with the tools before it, the large static prefix) and the end of
// the conversation, which rolls forward every turn so the next one reads
// this prefix back. Gemini caches implicitly and is given none.
type CacheRetention = SimpleStreamOptions["cacheRetention"];
export type CacheControl = { [ANTHROPIC_OPTIONS]: { cacheControl: { type: "ephemeral"; ttl?: "1h" } } };

// "long" asks for the one-hour TTL, which Vertex's Claude accepts (seen as
// ephemeral_1h_input_tokens in its usage). What the caller asked for
// stands — "short" stays five minutes; `ttl1h` is for a caller that asked
// for nothing, as magpie's bridge does.
export function cacheControlFor(model: Model<Api>, retention: CacheRetention, ttl1h = false): CacheControl | undefined {
  if (retention === "none" || familyOf(model.id) !== "claude") return undefined;
  const hour = retention === "long" || (retention === undefined && ttl1h);
  return { [ANTHROPIC_OPTIONS]: { cacheControl: { type: "ephemeral", ...(hour ? { ttl: "1h" as const } : {}) } } };
}

// Anthropic takes tool call ids matching ^[a-zA-Z0-9_-]{1,64}$; other
// providers' ids can be longer and carry other characters (OpenAI Responses'
// are 450+ characters with "|"). Gemini on Vertex is sent no ids at all.
// The mapping is deterministic and keeps ids apart: a cleaned id that had to
// change gets a short hash of the original.
const CLAUDE_TOOL_ID = /^[a-zA-Z0-9_-]{1,64}$/;
function claudeToolId(id: string): string {
  if (CLAUDE_TOOL_ID.test(id)) return id;
  let hash = 0x811c9dc5;
  for (let i = 0; i < id.length; i++) hash = Math.imul(hash ^ id.charCodeAt(i), 0x01000193) >>> 0;
  return `${id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 55)}_${hash.toString(36).padStart(7, "0").slice(0, 8)}`;
}

const IMAGE_OMITTED = "(image omitted: model does not support images)";
function withoutImages<T extends TextContent | ImageContent>(content: T[]): Array<T | TextContent> {
  const out: Array<T | TextContent> = [];
  for (const block of content) {
    if (block.type !== "image") out.push(block);
    else if ((out.at(-1) as TextContent | undefined)?.text !== IMAGE_OMITTED) out.push({ type: "text", text: IMAGE_OMITTED });
  }
  return out;
}

// What can be replayed of a transcript, as pi's own adapters replay it:
// - An assistant turn that ended in error or was aborted is incomplete, and
//   is left out: its half-made tool calls would have no results, and the
//   AI SDK refuses such a prompt before anything is sent.
// - A tool call that got no result (the tool was interrupted) is given one:
//   an error "No result provided", where its results would have been.
// - A system message between a call and its results does not close the
//   call; it is held back and put after the results.
// - A model that takes no images is given a placeholder for each.
// - For Claude, another model's tool call ids are made ones Anthropic takes.
export function replayableMessages(messages: Message[], model: Model<Api>): Message[] {
  const claude = familyOf(model.id) === "claude";
  const vision = model.input.includes("image");
  const ids = new Map<string, string>();
  const idFor = (id: string) => {
    if (!claude) return id;
    let mapped = ids.get(id);
    if (!mapped) ids.set(id, (mapped = claudeToolId(id)));
    return mapped;
  };
  const out: Message[] = [];
  let pending: Array<{ id: string; name: string }> = [];
  const answered = new Set<string>();
  const held: Message[] = [];
  const close = () => {
    for (const call of pending) {
      if (answered.has(call.id)) continue;
      out.push({ role: "toolResult", toolCallId: call.id, toolName: call.name, content: [{ type: "text", text: "No result provided" }], isError: true, timestamp: Date.now() });
    }
    pending = [];
    answered.clear();
    out.push(...held);
    held.length = 0;
  };
  for (const message of messages) {
    if (message.role === "assistant") {
      close();
      if (message.stopReason === "error" || message.stopReason === "aborted") continue;
      const content = message.content.map((block) => (block.type === "toolCall" && claude ? { ...block, id: idFor(block.id) } : block));
      pending = content.filter((block): block is Extract<typeof block, { type: "toolCall" }> => block.type === "toolCall").map((call) => ({ id: call.id, name: call.name }));
      out.push({ ...message, content });
    } else if (message.role === "toolResult") {
      const toolCallId = idFor(message.toolCallId);
      answered.add(toolCallId);
      out.push({ ...message, toolCallId, ...(vision ? {} : { content: withoutImages(message.content) }) });
    } else if (message.role === "system") {
      if (pending.length) held.push(message);
      else out.push(message);
    } else {
      close();
      out.push(vision || typeof message.content === "string" ? message : { ...message, content: withoutImages(message.content) });
    }
  }
  close();
  return out;
}

export function convertMessages(messages: Message[], model: Model<Api>, cacheControl?: CacheControl): ModelMessage[] {
  const family = familyOf(model.id);
  const converted: ModelMessage[] = [];

  const deferredImages: Array<TextPart | FilePart> = [];
  const flushImages = () => {
    if (!deferredImages.length) return;
    // Right after the tool results, before what came next.
    const at = converted.findLastIndex((m) => m.role === "tool") + 1;
    converted.splice(at, 0, { role: "user", content: deferredImages.splice(0) });
  };

  for (const message of replayableMessages(messages, model)) {
    if (message.role === "user") {
      const content = convertUserContent(message.content);
      const last = converted.at(-1);
      if (last?.role === "user") {
        // Two user turns in a row, as a skipped turn leaves them: one turn,
        // as Gemini takes no two in a row (Anthropic's SDK merges them too).
        const parts = (value: typeof content | typeof last.content) => (typeof value === "string" ? [{ type: "text" as const, text: value }] : value);
        last.content = [...parts(last.content), ...parts(content)] as typeof last.content;
      } else {
        converted.push({ role: "user", content });
      }
    } else if (message.role === "assistant") {
      const own = message.provider === model.provider && message.model === model.id;
      const content = family === "claude" ? convertClaudeAssistant(message, own) : convertGeminiAssistant(message, own);
      if (content.length > 0) converted.push({ role: "assistant", content });
    } else if (message.role === "toolResult") {
      // Anthropic refuses an error tool result that holds anything but text:
      // its images follow the turn's tool results, captioned, in the same
      // user turn (as pi's own Anthropic adapter sends them).
      const images = message.isError && family === "claude" ? message.content.filter((part): part is ImageContent => part.type === "image") : [];
      const result = images.length ? { ...message, content: message.content.filter((part) => part.type !== "image") } : message;
      converted.push({
        role: "tool",
        content: [{ type: "tool-result", toolCallId: message.toolCallId, toolName: message.toolName, output: convertToolResultContent(result) }],
      });
      if (images.length) {
        deferredImages.push(
          { type: "text", text: `Images from the error result of tool call ${message.toolCallId} (${message.toolName}):` },
          ...images.map((image) => ({ type: "file" as const, data: image.data, mediaType: image.mimeType })),
        );
      }
    }
    // The tool results of a turn are done once something else comes.
    if (deferredImages.length && message.role !== "toolResult") flushImages();
  }
  flushImages();

  const last = converted[converted.length - 1];
  if (last && cacheControl) last.providerOptions = cacheControl;
  return converted;
}

export function convertTools(tools: Tool[] | undefined): ToolSet | undefined {
  if (!tools || tools.length === 0) return undefined;

  const converted: ToolSet = {};
  for (const tool of tools) {
    converted[tool.name] = { description: tool.description, inputSchema: jsonSchema(tool.parameters) };
  }
  return converted;
}

type Reasoning = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";
const LEVELS = new Set<Reasoning>(["minimal", "low", "medium", "high", "xhigh", "max"]);

// The thinking a request asks for, in the AI SDK's terms; each SDK turns it
// into its family's own control and clamps it to what the model supports:
// Gemini 3 and later a thinkingLevel, Gemini 2.5 a thinkingBudget, Claude an
// effort with adaptive thinking (a budget on older ones).
//
// - A model that does not reason is left to its default.
// - A reasoning model asked for no level gets pi's level off: "none" where
//   the model can turn thinking off, else its lowest level, unshown, as
//   pi's own adapters do (Gemini 3 Pro and Claude Opus 5.5 cannot).
// - A level the model does not have moves to the nearest one it does, as pi
//   moves it.
// - A catalog's thinkingLevelMap may rename a level for the model.
//
// Asked-for thinking is shown: Gemini only sends thought summaries with
// includeThoughts, and the Anthropic SDK asks for summarized display itself.
export function vertexReasoning(model: Model<Api>, level: SimpleStreamOptions["reasoning"]): {
  reasoning?: Reasoning;
  providerOptions?:
    | { [VERTEX_OPTIONS]: { thinkingConfig: { includeThoughts: boolean } } }
    | { [ANTHROPIC_OPTIONS]: { effort: Reasoning } };
} {
  if (!model.reasoning) return {};
  const claude = familyOf(model.id) === "claude";
  // pi's type has no "off" here (it sends no level for off), but a caller
  // that says "off" means it, and is given the same as one that says nothing.
  const off = !level || (level as string) === "off";
  const clamped = clampThinkingLevel(model, off ? "off" : level);
  if (clamped === "off") return { reasoning: "none" };
  const mapped = model.thinkingLevelMap?.[clamped];
  const effort = (typeof mapped === "string" ? mapped.toLowerCase() : clamped) as Reasoning;
  if (!LEVELS.has(effort)) return { reasoning: "none" };
  // Off on a Claude that cannot turn thinking off: the lowest effort, with
  // no thinking block asked for (what the SDK does for "none", without the
  // warning it logs on every request).
  if (off && claude) return { providerOptions: { [ANTHROPIC_OPTIONS]: { effort } } };
  if (off || claude) return { reasoning: effort };
  return {
    reasoning: effort,
    providerOptions: { [VERTEX_OPTIONS]: { thinkingConfig: { includeThoughts: true } } },
  };
}
