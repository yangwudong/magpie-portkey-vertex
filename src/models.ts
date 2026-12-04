// The model list: the catalog, and what the account's Portkey provider allows.
import type { ProviderModelConfig } from "@earendil-works/pi-coding-agent";
import { accountFormOf, BASE_URL_ENV, LOCATION_ENV, PROJECT_ENV, PROVIDER_ENV, resolveTemplateHeaders, withoutCouriers } from "./account.ts";
import type { ModelConfig, PortkeyConfig } from "./config.ts";
import { familyOf, vertexModelId } from "./convert.ts";
import { modelListRefusal, readGatewayRefusal } from "./errors.ts";

// The minimal shape of pi's RefreshModelsContext this extension uses. Kept
// structural so it stays assignable to the real contract.
export interface GatewayModelContext {
  credential?: { type: string; key?: string; env?: Record<string, string> };
  baseUrl?: string;
  allowNetwork: boolean;
  signal: AbortSignal;
}

// Model-level headers must never carry `$VAR` templates: pi resolves them
// without the account's credential env in scope and throws on the missing
// variable. Templates stay at the provider level only.
function modelHeaders(headers: Record<string, string>): Record<string, string> | undefined {
  const plain = Object.fromEntries(Object.entries(headers).filter(([, value]) => !value.includes("$")));
  return Object.keys(plain).length > 0 ? plain : undefined;
}

// Fields an entry leaves out take the same defaults a discovered id gets, so
// a bare id means the same thing in a config file as on /models.
export function toProviderModels(models: ModelConfig[], headers: Record<string, string>): ProviderModelConfig[] {
  return models.map((model) => {
    const defaults = discoveredModelDefaults(model.id);
    return {
      id: model.id,
      name: model.name || model.id,
      reasoning: model.reasoning ?? defaults.reasoning,
      thinkingLevelMap: model.thinkingLevelMap ?? defaults.thinkingLevelMap,
      input: model.input ?? defaults.input,
      cost: {
        input: model.cost?.input ?? 0,
        output: model.cost?.output ?? 0,
        cacheRead: model.cost?.cacheRead ?? 0,
        cacheWrite: model.cost?.cacheWrite ?? 0,
      },
      contextWindow: model.contextWindow ?? defaults.contextWindow,
      maxTokens: model.maxTokens ?? defaults.maxTokens,
      headers: modelHeaders(headers),
    };
  });
}

type ChatModelConfig = Extract<ProviderModelConfig, { reasoning: unknown }>;

// Defaults for an id the catalog does not know. Zero cost keeps accounting
// honest rather than inventing a price.
// - Gemini 2.5 and later think, take images, and have a 1M context with 64K
//   out; pi leaves xhigh and max out unless a map names them, which no
//   Gemini does. Older ids get the older floor.
// - Claude 4.6 and later think adaptively up to max, with a 1M context; the
//   5.5 generation and later cannot turn thinking off. Older Claude ids get
//   200K and a thinking budget (no xhigh or max).
function discoveredModelDefaults(id: string): Pick<ChatModelConfig, "reasoning" | "thinkingLevelMap" | "input" | "cost" | "contextWindow" | "maxTokens"> {
  const cost = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
  if (familyOf(id) === "claude") {
    const { family, major, minor } = claudeVersion(vertexModelId(id));
    const atLeast = (m: number, n: number) => major > m || (major === m && minor >= n);
    if (atLeast(4, 6)) {
      return {
        reasoning: true,
        // Opus and Sonnet 5.5 and later always think; Haiku can stop.
        thinkingLevelMap: { xhigh: "xhigh", max: "max", ...(atLeast(5, 5) && family !== "haiku" ? { off: null } : {}) },
        input: ["text", "image"], cost, contextWindow: 1_000_000, maxTokens: 128_000,
      };
    }
    return { reasoning: atLeast(3, 7), input: ["text", "image"], cost, contextWindow: 200_000, maxTokens: atLeast(4, 0) ? 64_000 : 8192 };
  }
  const version = /^gemini-(\d+)(?:\.(\d+))?/.exec(id);
  const major = Number(version?.[1] ?? 0);
  const minor = Number(version?.[2] ?? 0);
  if (major >= 3 || (major === 2 && minor >= 5)) {
    return { reasoning: true, input: ["text", "image"], cost, contextWindow: 1_048_576, maxTokens: 65_536 };
  }
  return { reasoning: false, input: ["text", "image"], cost, contextWindow: 1_048_576, maxTokens: 8192 };
}

// A Claude id's family and version, in either of Anthropic's namings:
// claude-{family}-{major}[-{minor}] (claude-opus-4-6, claude-sonnet-4@2025…)
// or the older claude-{major}[-{minor}]-{family} (claude-3-7-sonnet@2025…).
// A minor version may have two digits; a date suffix is no minor.
function claudeVersion(id: string): { family: string; major: number; minor: number } {
  const newer = /^claude-([a-z]+)-(\d+)(?:-(\d{1,2}))?(?=$|[@-])/.exec(id);
  if (newer) return { family: newer[1], major: Number(newer[2]), minor: Number(newer[3] ?? 0) };
  const older = /^claude-(\d+)(?:-(\d{1,2}))?-([a-z]+)(?=$|[@-])/.exec(id);
  if (older) return { family: older[3], major: Number(older[1]), minor: Number(older[2] ?? 0) };
  return { family: "", major: 0, minor: 0 };
}

// What can hold a conversation through this provider: Gemini's chat models
// and Vertex's Claude. Portkey's catalog lists more on a Vertex provider —
// image, speech, transcription, embedding models, self-deployed endpoints —
// that speak neither protocol.
export function isChatModel(id: string): boolean {
  if (/^anthropic\.claude-|^claude-/.test(id)) return true;
  if (!/^gemini-/.test(id)) return false;
  return !/(image|imagen|tts|transcribe|live|embedding|translate|audio|banana|omni|computer-use|robotics)/.test(id);
}

// Portkey's catalog names a model `@provider/id`; some lists name it by its
// Vertex resource (publishers/google/models/id) or publisher (google.id).
// Requests take the id without either, with Claude's `anthropic.` kept: that
// is how the catalog names it, and the request strips it (vertexModelId).
function bareId(id: string): string {
  const anthropic = /(?:^|\/)publishers\/anthropic\/models\/([^/]+)$/.exec(id);
  if (anthropic) return `anthropic.${anthropic[1]}`;
  return id.replace(/^.*\//, "").replace(/^google\./, "");
}

// Lists what the account may use: the Model Catalog of its Portkey provider
// (GET /models with x-portkey-fetch-integrated-models), not the upstream's
// own list, which has models the integration refuses (412
// model_not_allowed). The chat models listed are what the account gets:
// bundled catalog entries keep their metadata, ids the catalog does not know
// get the defaults above, and bundled ones the provider does not allow are
// left out. Models from the config file are always kept: someone put them
// there on purpose. Throws so magpie logs the reason and keeps the
// registered catalog.
export async function discoverGatewayModels(
  config: PortkeyConfig,
  context: GatewayModelContext,
  send: typeof fetch = globalThis.fetch,
  log: (message: string) => void = console.error,
): Promise<ProviderModelConfig[]> {
  const catalog = () => toProviderModels(config.models, config.headers);
  if (!context.allowNetwork || context.signal.aborted) return catalog();
  const account = accountFormOf(context.credential);
  if (!account) throw new Error("portkey-vertex: the signed-in account carries no gateway to list models from");

  const base = account.baseUrl.replace(/\/+$/, "");
  const headers = withoutCouriers(resolveTemplateHeaders(config.headers, {
    [BASE_URL_ENV]: account.baseUrl,
    [PROVIDER_ENV]: account.provider,
    [PROJECT_ENV]: account.project,
    [LOCATION_ENV]: account.location,
  }));
  const res = await send(`${base}/models`, {
    // The key in Portkey's own header only: no Authorization is ever sent.
    headers: { ...headers, "x-portkey-api-key": account.apiKey, "x-portkey-fetch-integrated-models": "true" },
    signal: context.signal,
  });
  if (!res.ok) {
    // Every path reads or lets go of the body, so the connection is freed.
    if (res.status === 404) {
      await res.body?.cancel().catch(() => {});
      return catalog();
    }
    if (res.status === 400 || res.status === 401 || res.status === 403 || res.status === 412 || res.status === 446) {
      const text = await res.text();
      const refusal = readGatewayRefusal(res.status, text);
      if (refusal.kind !== "unknown") {
        log(`portkey-vertex: ${modelListRefusal(res.status, text)}`);
        return catalog();
      }
    } else {
      await res.body?.cancel().catch(() => {});
    }
    throw new Error(`portkey-vertex: GET ${base}/models answered ${res.status}`);
  }

  // A refusal can also arrive in a 200: the gateway wraps what the upstream
  // answered, and then the list is not a list.
  const text = await res.text();
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    body = undefined;
  }
  const list = Array.isArray((body as { data?: unknown } | null)?.data)
    ? (body as { data: unknown[] }).data
    : Array.isArray(body)
      ? body
      : undefined;
  const entries = list ?? [];
  const listed: string[] = [];
  for (const entry of entries as Array<string | { id?: unknown; slug?: unknown }>) {
    const raw = typeof entry === "string" ? entry : typeof entry?.slug === "string" ? entry.slug : typeof entry?.id === "string" ? entry.id : undefined;
    const id = raw ? bareId(raw) : undefined;
    if (id && isChatModel(id) && !listed.includes(id)) listed.push(id);
  }
  if (!listed.length) {
    log(`portkey-vertex: ${
      !list ? modelListRefusal(res.status, text)
        : entries.length ? "the provider allows no chat model this plugin can serve; the built-in catalog stays"
          : "the provider listed no models; the built-in catalog stays"
    }`);
    return catalog();
  }

  const known = new Map(catalog().map((model) => [model.id, model]));
  const fromFile = new Set(config.models.filter((model) => model.fromConfig).map((model) => model.id));
  const models: ProviderModelConfig[] = listed.map((id) => known.get(id) ?? {
    id, name: id, ...discoveredModelDefaults(id), headers: modelHeaders(config.headers),
  });
  for (const id of fromFile) if (!listed.includes(id)) models.push(known.get(id)!);
  return models;
}
