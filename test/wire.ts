// Vertex's streamGenerateContent?alt=sse replies, as Google sends them:
// `data: {GenerateContentResponse}` events separated by CRLF CRLF. Tests run
// the SDK's own SSE parser on them, without contacting Portkey.
export type Chunk = Record<string, unknown>;

export const usage = { promptTokenCount: 11, candidatesTokenCount: 7, thoughtsTokenCount: 2, cachedContentTokenCount: 3, totalTokenCount: 20 };

export const part = (p: Record<string, unknown>, finishReason?: string, withUsage = !!finishReason): Chunk => ({
  candidates: [{ content: { role: "model", parts: [p] }, ...(finishReason ? { finishReason } : {}) }],
  ...(withUsage ? { usageMetadata: usage } : {}),
  modelVersion: "gemini-test",
  responseId: "resp-1",
});

export const textChunks = (text = "Hello 世界 🐦"): Chunk[] => [
  part({ text: text.slice(0, 3) }),
  part({ text: text.slice(3) }, "STOP"),
];

export function sseBody(chunks: Chunk[]): string {
  return chunks.map((chunk) => `data: ${JSON.stringify(chunk)}\r\n\r\n`).join("");
}

export function wireResponse(chunks = textChunks(), headers: Record<string, string> = {}): Response {
  const data = Buffer.from(sseBody(chunks));
  return new Response(new ReadableStream({
    start(controller) {
      // Split events, lines and multibyte UTF-8 characters across reads.
      for (let i = 0; i < data.length; i += 7) controller.enqueue(data.subarray(i, i + 7));
      controller.close();
    },
  }), { headers: { "content-type": "text/event-stream", "x-portkey-trace-id": "trace-ok", ...headers } });
}

// Vertex's streamRawPredict for Claude: Anthropic's Messages SSE.
export type AnthropicEvent = Record<string, unknown> & { type: string };
export const claudeUsage = { input_tokens: 5, cache_creation_input_tokens: 4, cache_read_input_tokens: 3, output_tokens: 2 };
export const claudeText = (text = "Hello 世界 🐦", stop = "end_turn"): AnthropicEvent[] => [
  { type: "message_start", message: { id: "msg_vrtx_1", type: "message", role: "assistant", model: "claude-opus-5-5", content: [], stop_reason: null, usage: { ...claudeUsage, output_tokens: 1 } } },
  { type: "content_block_start", index: 0, content_block: { type: "text", text: "" } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: text.slice(0, 3) } },
  { type: "content_block_delta", index: 0, delta: { type: "text_delta", text: text.slice(3) } },
  { type: "content_block_stop", index: 0 },
  { type: "message_delta", delta: { stop_reason: stop, stop_sequence: null }, usage: { output_tokens: 9 } },
  { type: "message_stop" },
];
export function claudeResponse(events: AnthropicEvent[] = claudeText()): Response {
  const data = Buffer.from(events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join(""));
  return new Response(new ReadableStream({
    start(controller) {
      for (let i = 0; i < data.length; i += 7) controller.enqueue(data.subarray(i, i + 7));
      controller.close();
    },
  }), { headers: { "content-type": "text/event-stream; charset=utf-8", "x-portkey-trace-id": "trace-claude" } });
}
