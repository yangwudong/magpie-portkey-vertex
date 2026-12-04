# Portkey reference (Vertex AI)

What this provider relies on Portkey for, where each fact comes from, and what
is not yet confirmed. Written in December 2026 after reading Portkey's
documentation (`docs.portkey.ai`, `.md` pages via `llms.txt`) and the
open-source gateway (`Portkey-AI/gateway`, commit `669825c`). The Bedrock
sibling, `magpie-portkey-bedrock`, has a longer reference on logging, retries
and refusals; what holds for every route is not repeated here.

"Documented" means Portkey's documentation says it. "Source" means it was read
in the open-source gateway. "Unverified" means this provider depends on it and
nobody has yet confirmed it against the managed gateway.

## Which route, and why

Portkey offers three ways to reach Gemini on Vertex AI:

| Route | Shape | Used here |
| --- | --- | --- |
| `/v1/chat/completions` | OpenAI's, translated by the gateway | no |
| `/v1/messages` | Anthropic's, Claude models only | no |
| `/v1/{vertex path}` (passthrough) | Vertex's own `generateContent` | **yes** |

The unified route translates, and translation loses what this provider exists
to keep: Gemini's `thoughtSignature` on every part (Portkey's OpenAI shape
carries it on tool calls only, and needs `strict_open_ai_compliance: false`
even for that), streamed thought summaries, and `parametersJsonSchema` tools.
The passthrough route carries Vertex's native request and response untouched.

- Portkey documents this route for Google's own GenAI SDK: `base_url` set to
  the gateway, `x-portkey-api-key` and `x-portkey-provider` as headers, and
  `vertexai=True` with a project and location. **Documented** —
  `integrations/llms/vertex-ai`, "Google GenAI SDK (Gemini-only)". The SDK
  there sends a dummy token; the gateway does the authentication.
- "Gemini models only" is said of Google's GenAI SDK, which speaks
  `generateContent`. **Documented**, same section. Claude is served on the
  same passthrough route in its own protocol (see "Claude on Vertex").

## What this provider sends

`POST {gateway}/v1/v1beta1/projects/{project}/locations/{location}/publishers/google/models/{id}:streamGenerateContent?alt=sse`

built by `@ai-sdk/google-vertex` (its `edge` entry, in express mode — see
below), with these headers:

| Header | Value | From |
| --- | --- | --- |
| `x-portkey-api-key` | the account's key | the sign-in form |
| `x-portkey-provider` | the account's Vertex provider slug | the sign-in form |
| `x-portkey-config` | a saved config's id, only when `configId` is set | `configId` |
| `x-portkey-debug` | `false` | the `log` switch |

No `Authorization` and no `x-goog-api-key` is sent.

### How the path is resolved

- The gateway answers `POST /v1/*` with its proxy handler. **Source** —
  `src/index.ts`, `app.post('/v1/*', requestValidator, proxyHandler)`.
- The proxy strips the first `/v1` and appends the rest to the provider's base
  URL. **Source** — `ProviderContext.getProxyPath`.
- For Vertex the base URL is the region host of the saved provider:
  `https://{region}-aiplatform.googleapis.com`, or
  `https://aiplatform.googleapis.com` for `global`. **Source** —
  `providers/google-vertex-ai/api.ts`, `getBaseURL`. The managed gateway also
  routes `us`/`eu` to `aiplatform.{region}.rep.googleapis.com`. **Documented**
  — `integrations/llms/vertex-ai`, "Supported Regions".
- So the project and location in the path must be the provider's: the gateway
  takes the host from the provider and the path from the request, and Google
  refuses a path whose location does not match its host. That is why the
  sign-in form asks for both. **Inferred** from the two facts above.
- The path's API version (`v1beta1`) is the SDK's choice and goes through as
  it is. Portkey's own unified route uses `v1`. Both are Google's.
- The gateway treats a Vertex request whose URL contains `stream` as
  streaming, and splits Gemini's SSE on `\r\n\r\n` for `/publishers/google`
  paths. **Source** — `utils.ts`, `getStreamingMode`, `getStreamModeSplitPattern`.
  With no response transformer on the proxy route, events are passed through
  as Google sent them.

### Why no Authorization header

- On the proxy route the gateway copies every client header that is not an
  `x-portkey-*` header onto the upstream request, **after** the headers it set
  from the provider. **Source** — `handlerUtils.ts`, `constructRequestHeaders`:
  `{ ...baseHeaders, ...headers, ...forwardHeadersMap, ...proxyHeaders }`.
- The Vertex provider sets `Authorization: Bearer {token}`, minted from the
  saved service account. **Source** — `providers/google-vertex-ai/api.ts`,
  `headers`.
- So in the open-source gateway a client `Authorization` replaces Google's
  token. On the managed gateway, requests without one succeed for both
  families. **Observed**. This provider sends none: nothing needs one, and
  the Portkey key should not go to Google.
- `@ai-sdk/google-vertex` would otherwise authenticate on its own: with no API
  key it loads Google credentials (`google-auth-library`, or a JWT in the edge
  build). Express mode (an API key) skips that and sends `x-goog-api-key`
  instead. The provider uses express mode with a placeholder key and removes
  the header in its `fetch`. Express mode has one consequence: tuned-model
  endpoints are refused by the SDK. They are not Gemini publisher models and
  not on this route anyway.

## The provider in Portkey

- Add **Google Vertex AI** in Model Catalog with a **service account JSON**
  and a region; its slug is what the sign-in form asks for. **Documented** —
  `integrations/llms/vertex-ai`, "Add Provider in Model Catalog".
- A provider set up with only a project and region (no service account)
  expects an OAuth access token in `Authorization` on every request.
  **Documented**, same page, "Authentication Note". This provider sends none,
  so such a provider does not work with it.
- A self-hosted gateway on GKE with Workload Identity mints the token from the
  metadata server, and needs no service account file. **Documented**.
- The service account needs `roles/aiplatform.user`. **Documented**.

## The model list

- `GET /v1/models` with an `@provider-slug` proxies the provider's own list;
  Google Vertex AI is among the providers that support it. **Documented** —
  `api-reference/inference-api/models/models`, "Supported Providers".
- What the managed gateway returns for Vertex — ids as `gemini-…`,
  `google.gemini-…` or `publishers/google/models/gemini-…` — is
  **unverified**; all three are read as the bare id, and anything that is not
  `gemini-*` is dropped.
- The route needs the `models.list` or `completions.write` scope. A refusal
  keeps the catalog and is logged. **Documented**.

## Thinking and thought signatures

- Gemini 3 and later take `thinkingConfig.thinkingLevel`; Gemini 2.5 takes
  `thinkingBudget`. The SDK chooses per model; `includeThoughts: true` asks
  for thought summaries. Google's documentation, applied by
  `@ai-sdk/google`.
- Gemini returns `thoughtSignature` on parts (text, thought, function call)
  and validates it when the turn is replayed; a Gemini 3 function call
  replayed without one is refused with a 400 unless it carries the
  documented `skip_thought_signature_validator`. The SDK injects that
  sentinel when a signature is missing. Google's documentation
  (`ai.google.dev/gemini-api/docs/thought-signatures`), implemented in
  `@ai-sdk/google`.
- This provider keeps each signature on its pi block (`textSignature`,
  `thinkingSignature`, `thoughtSignature`) and replays it only to the same
  provider and model. magpie's Anthropic bridge keeps tool-call signatures by
  call id across turns (`keepSig` in its `pi.js`); thinking and text
  signatures go back through Anthropic's `signature` field.

## Logging

- `x-portkey-debug: false` keeps request and response content out of
  Portkey's logs on the passthrough route. **Observed** (confirmed in the
  Logs page, December 2026).

## Caching

- Gemini caches prompts implicitly on Vertex: with a ~11K token system
  prompt, the first call read nothing and the next four read 8,895 tokens
  each. **Observed**; the cached part is reported as
  `cachedContentTokenCount` and billed at the cache-read price. Nothing has
  to be marked, and no checkpoint is sent. Explicit context caches (`cachedContents`) exist too and are
  not used. **Documented** — `integrations/llms/vertex-ai`, "Explicit
  context caching".
- `x-portkey-debug: false` turns off Portkey's own response cache, which is a
  different thing. **Documented** — `product/ai-gateway/cache-simple-and-semantic`.

## Claude on Vertex

- Portkey's catalog names Vertex's Claude models `anthropic.claude-…`.
  **Documented** — `integrations/llms/vertex-ai` ("prepend `anthropic.`").
- On the passthrough route Claude takes Anthropic's Messages body plus
  `anthropic_version: "vertex-2023-10-16"`, at
  `{gateway}/v1/v1/projects/{p}/locations/{l}/publishers/anthropic/models/{id}:streamRawPredict`
  (`:rawPredict` without streaming), and answers Anthropic's own SSE.
  **Observed**, December 2026. The same path with `:generateContent` is
  refused: `Publisher Model … is not servable in region global`
  (`FAILED_PRECONDITION`).
- No `Authorization` is needed here either. **Observed**.
- Claude caches only at explicit `cache_control` checkpoints. With a ~13K
  token system prompt the first call wrote 13,202 tokens and the following
  calls read 13,202; a checkpoint on the last message also wrote the new
  turn (144 tokens). `ttl: "1h"` is accepted and reported as
  `ephemeral_1h_input_tokens`. **Observed**.
- Thinking on Opus 5.5 and Sonnet 5.5 is adaptive and cannot be turned off;
  `effort` (`low`…`max`) sets how much. At `low` neither model showed a
  thinking block on simple questions; at `max` both did, signed. Sonnet 5.5
  at `high` often skips it. **Observed**. A replayed signed thinking block
  was accepted. **Observed**.

## Where project and region come from

- They are on the saved provider: `GET {control plane}/providers/{slug}`
  (Admin API, "Retrieve Provider") returns `model_config.vertexRegion` and,
  for a service-account provider, `model_config.vertexServiceAccountJson`
  with its `project_id` (the private key masked out). A provider saved with
  a project field has `vertexProjectId` instead. **Documented** — the Admin
  API's `VertexAIConfiguration` schema; **observed** with an ordinary
  workspace API key (no admin scope needed). `GET /integrations/{slug}` was
  refused (403) with the same key.
- The control plane is `https://api.portkey.ai/v1`, not the gateway: the
  gateway answers `/v1/providers` as a passthrough request and refuses it
  without a provider header. **Observed**. A self-hosted control plane is
  set with `controlPlaneUrl` in the config file.
- The plugin reads the slug's own provider at sign-in, and failing that the
  first Vertex provider of the key that has both values (`GET /providers`).
  Only if neither answers does the form ask.
- The project must be in the path: without one Google answers
  `RESOURCE_PROJECT_INVALID`, and `projects/-` is refused. **Observed**.

## Model discovery

- `GET /v1/models` with `x-portkey-fetch-integrated-models: true` returns the
  provider's Model Catalog — what the integration allows — with ids
  `@{provider}/{slug}` and a `slug` field. Without the header it proxies
  Google's own list, which includes models the integration refuses with a
  412 `model_not_allowed`. **Observed**.
- The catalog also lists image, speech, transcription, embedding models and
  self-deployed endpoints (`endpoints.{id}`); they are dropped. It can list a
  model Google no longer serves (`gemini-3-pro-preview` answered 404).

## Replaying a transcript

What the plugin sends of a conversation, checked against the AI SDK and pi's
own adapters:

- Parallel tool results are one turn on both families. The AI SDK's
  `convertToLanguageModelPrompt` merges adjacent `tool` messages before a
  provider sees them. **Source**, and a regression test.
- An assistant turn that ended in error or was aborted is not replayed. A
  tool call that has no result gets an error result, "No result provided".
  Without this, the AI SDK throws `MissingToolResultsError` locally, the
  request is never sent, and the conversation cannot go on. **Source**
  (`convertToLanguageModelPrompt`), and seen on the managed gateway: after
  the fix, a conversation with an aborted tool turn in it carries on for
  both Gemini and Claude.
- Another provider's tool call ids are made ones Anthropic takes
  (`^[a-zA-Z0-9_-]{1,64}$`) for Claude. Gemini on Vertex is sent no ids.
  **Source**.
- A Claude error tool result that holds images is sent as text, with the
  images after the turn's results. Anthropic refuses images inside an error
  result. **Source** (pi's `splitErrorToolResultImages`).
- A Claude one-hour cache write is reported as `cache_creation.ephemeral_1h_input_tokens`
  and priced at twice the input price. **Observed**: 7,823 tokens written
  for an hour cost exactly 2× input.

## Open questions

1. Block Inline Configs refusals on this route have the same body as on
   `/v1/chat/completions` (not seen: this organization does not block).
2. Explicit Gemini context caches (`cachedContents`) through the passthrough.
