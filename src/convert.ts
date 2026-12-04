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

  return {
    type: "content" as const,
    value: [
      ...(text ? [{ type: "text" as const, text: message.isError ? `Error: ${text}` : text }] : []),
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
// stands; `ttl1h` is for a caller that asked for nothing, as magpie's bridge
// does.
export function cacheControlFor(model: Model<Api>, retention: CacheRetention, ttl1h = false): CacheControl | undefined {
  if (retention === "none" || familyOf(model.id) !== "claude") return undefined;
  return { [ANTHROPIC_OPTIONS]: { cacheControl: { type: "ephemeral", ...(retention === "long" || ttl1h ? { ttl: "1h" as const } : {}) } } };
}

export function convertMessages(messages: Message[], model: Model<Api>, cacheControl?: CacheControl): ModelMessage[] {
  const family = familyOf(model.id);
  const converted: ModelMessage[] = [];

  for (const message of messages) {
    if (message.role === "user") {
      converted.push({ role: "user", content: convertUserContent(message.content) });
    } else if (message.role === "assistant") {
      const own = message.provider === model.provider && message.model === model.id;
      const content = family === "claude" ? convertClaudeAssistant(message, own) : convertGeminiAssistant(message, own);
      if (content.length > 0) converted.push({ role: "assistant", content });
    } else if (message.role === "toolResult") {
      converted.push({
        role: "tool",
        content: [{ type: "tool-result", toolCallId: message.toolCallId, toolName: message.toolName, output: convertToolResultContent(message) }],
      });
    }
  }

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
  const clamped = clampThinkingLevel(model, level ?? "off");
  if (clamped === "off") return { reasoning: "none" };
  const mapped = model.thinkingLevelMap?.[clamped];
  const effort = (typeof mapped === "string" ? mapped.toLowerCase() : clamped) as Reasoning;
  if (!LEVELS.has(effort)) return { reasoning: "none" };
  // Off on a Claude that cannot turn thinking off: the lowest effort, with
  // no thinking block asked for (what the SDK does for "none", without the
  // warning it logs on every request).
  if (!level && claude) return { providerOptions: { [ANTHROPIC_OPTIONS]: { effort } } };
  if (!level || claude) return { reasoning: effort };
  return {
    reasoning: effort,
    providerOptions: { [VERTEX_OPTIONS]: { thinkingConfig: { includeThoughts: true } } },
  };
}
