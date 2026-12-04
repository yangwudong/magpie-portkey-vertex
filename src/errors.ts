// Error text: what failed, and for blocked responses, why.
import type { FinishReason } from "ai";

// What Vertex says about a finished response, from the SDK's provider
// metadata: the prompt's block reason, the candidate's safety ratings and
// Google's own sentence on why it stopped.
export interface VertexFinishDetails {
  promptFeedback?: { blockReason?: string | null; blockReasonMessage?: string | null; safetyRatings?: SafetyRating[] | null } | null;
  safetyRatings?: SafetyRating[] | null;
  finishMessage?: string | null;
}
interface SafetyRating {
  category?: string | null;
  probability?: string | null;
  severity?: string | null;
  blocked?: boolean | null;
}

// The categories a response or prompt was blocked for, as Vertex rated them.
export function safetyFindings(details: VertexFinishDetails | undefined): string[] {
  const ratings = [...(details?.promptFeedback?.safetyRatings ?? []), ...(details?.safetyRatings ?? [])];
  const found = new Set<string>();
  for (const rating of ratings) {
    if (!rating?.blocked || !rating.category) continue;
    const how = [rating.probability, rating.severity].filter((v) => typeof v === "string" && v).join(", ");
    found.add(`${rating.category.replace(/^HARM_CATEGORY_/, "")}${how ? ` (${how})` : ""}`);
  }
  return [...found];
}

// Name the cause so a blocked response is not mistaken for a gateway outage.
export function finishErrorMessage(reason: FinishReason | undefined, raw: string | undefined, details?: VertexFinishDetails): string {
  const detail = raw ? ` (finishReason: ${raw})` : "";
  const said = details?.finishMessage || details?.promptFeedback?.blockReasonMessage;
  const words = said ? ` Vertex said: ${said.replace(/\s+/g, " ").trim().slice(0, 300)}.` : "";
  // Claude's own refusal to answer (stop_reason "refusal").
  if (reason === "content-filter" && raw === "refusal") {
    return "Claude declined to answer (stop_reason: refusal). This is the model's content policy, not a gateway failure; the same request will likely be declined again.";
  }
  if (reason === "content-filter") {
    const prompt = details?.promptFeedback?.blockReason && details.promptFeedback.blockReason === raw;
    const fired = safetyFindings(details);
    return `${prompt ? "The prompt was" : "Response"} blocked by Vertex AI safety filtering${detail}.${words} ` +
      (fired.length ? `Blocked categories: ${fired.join("; ")}. ` : "") +
      "This is a content policy decision, not a gateway failure; retrying the same request will likely be blocked again.";
  }
  if (reason === "error") return `Vertex AI ended the response with an error${detail}.${words}`;
  return `Vertex AI ended the response without a usable stop reason${detail}.${words}`.replace("finishReason", raw && /^[a-z_]+$/.test(raw) ? "stop_reason" : "finishReason");
}

// What a refusal from the gateway was. Portkey's own carry a code but no
// reason ("Portkey Error: Forbidden!. Error Code: 033"); Google's carry a
// gRPC status (PERMISSION_DENIED, UNAUTHENTICATED…) and, for IAM, the
// permission it denied. The resource in Google's sentence (it names the
// project) is left out: an error message gets copied into chats.
//
// Two more are an organization's policy rather than a fault:
// - "blocked": its Block Inline Configs setting refuses a request that names
//   a provider, config, host or forwarded headers inline, with a 400 whose
//   error.code says which (inline_provider_blocked, inline_config_blocked…).
// - "guardrail": a 446, a guardrail that denied the request. One kind is a
//   start hook refusing x-portkey-debug false, to keep clients from turning
//   off request logging.
export type GatewayRefusal =
  | { kind: "gcp"; status: string; permission?: string; disabled: boolean; code: number }
  | { kind: "anthropic"; type: string; status: number; quoted: string }
  | { kind: "portkey"; status: number; quoted: string }
  | { kind: "blocked"; code: string; quoted: string }
  | { kind: "guardrail"; debug: boolean; quoted: string }
  | { kind: "unknown"; status: number; quoted: string };

export function readGatewayRefusal(status: number, body: unknown): GatewayRefusal {
  const text = typeof body === "string" ? body : body == null ? "" : JSON.stringify(body);
  let object = body;
  if (typeof body === "string") {
    try { object = JSON.parse(body); } catch { object = undefined; }
  }
  // Google answers a list ([{error}]) on some streaming failures.
  if (Array.isArray(object)) object = object[0];
  const error = typeof object === "object" && object !== null
    ? (object as { error?: { message?: unknown; code?: unknown; status?: unknown } }).error
    : undefined;
  const said = typeof error?.message === "string" ? error.message : typeof (object as { message?: unknown })?.message === "string" ? (object as { message: string }).message : text;
  const quoted = redact(said).replace(/\s+/g, " ").trim().slice(0, 300).replace(/[.。]+$/, "");
  // Google's refusals of the credentials behind the Portkey provider.
  if (typeof error?.status === "string" && /^(PERMISSION_DENIED|UNAUTHENTICATED)$/.test(error.status)) {
    const permission = /Permission '([a-zA-Z0-9._-]+)' denied/.exec(said)?.[1];
    const disabled = /SERVICE_DISABLED|has not been used in project|is disabled/i.test(text);
    return { kind: "gcp", status: error.status, permission, disabled, code: status };
  }
  // Claude on Vertex answers in Anthropic's shape ({type: "error", error:
  // {type, message}}): a refusal of the credentials behind the provider, not
  // of the Portkey key.
  const anthropicType = (object as { type?: unknown } | undefined)?.type === "error" ? (error as { type?: unknown } | undefined)?.type : undefined;
  if (anthropicType === "authentication_error" || anthropicType === "permission_error") {
    return { kind: "anthropic", type: anthropicType, status, quoted };
  }
  if (status === 400 && typeof error?.code === "string" && /^inline_[a-z_]+_blocked$/.test(error.code)) {
    return { kind: "blocked", code: error.code, quoted };
  }
  if (status === 446) return { kind: "guardrail", debug: /x-portkey-debug/i.test(text), quoted };
  // A Google 400/403 has a status of its own and was handled above; what is
  // left of these is Portkey's.
  if (status === 401 || status === 403 || status === 412) return { kind: "portkey", status, quoted };
  return { kind: "unknown", status, quoted };
}

function blockedAdvice(code: string): string {
  switch (code) {
    case "inline_provider_blocked":
      return "This organization accepts only saved providers: sign in again with the provider's Model Catalog slug, written @your-provider, in place of a plain name such as vertex-ai.";
    case "inline_config_blocked":
      return "This organization accepts only saved configs: give configId a saved config's id (pc-…) rather than a config object, and take any x-portkey-config out of headers.";
    case "inline_custom_host_blocked":
    case "inline_provider_url_blocked":
      return "This organization accepts only the endpoint set on a saved provider: take the custom host or provider URL out of headers and set it on the provider in Portkey.";
    case "inline_forward_headers_blocked":
      return "This organization does not let a request forward headers: take x-portkey-forward-headers out of headers, and have forward_headers set on the saved provider instead.";
    default:
      return "This organization accepts only saved resources: reference saved providers and configs by their slug or id.";
  }
}

function refusalLine(refusal: GatewayRefusal): string {
  switch (refusal.kind) {
    case "anthropic":
      return `Vertex AI refused the credentials behind this Portkey provider for Claude: ${refusal.type} (HTTP ${refusal.status})${quote(refusal.quoted)}`;
    case "gcp":
      if (refusal.disabled) return `Google Cloud refused the request: the Vertex AI API is not enabled for the project behind this Portkey provider (HTTP ${refusal.code})`;
      if (refusal.permission) return `Google Cloud denied ${refusal.permission} to the credentials behind this Portkey provider (HTTP ${refusal.code})`;
      return `Google Cloud refused the credentials behind this Portkey provider: ${refusal.status} (HTTP ${refusal.code})`;
    case "portkey":
      return refusal.status === 412
        ? `Portkey stopped the request: a budget is exhausted (HTTP 412)${quote(refusal.quoted)}`
        : `Portkey refused the request (HTTP ${refusal.status})${quote(refusal.quoted)}`;
    case "blocked":
      return `Portkey refused the request: ${refusal.code} (HTTP 400)${quote(refusal.quoted)}`;
    case "guardrail":
      return `A Portkey guardrail denied the request (HTTP 446)${quote(refusal.quoted)}`;
    default:
      return `Portkey answered HTTP ${refusal.status}${quote(refusal.quoted)}`;
  }
}

function gcpAdvice(refusal: Extract<GatewayRefusal, { kind: "gcp" }>, what: string): string {
  if (refusal.disabled) return "Enable the Vertex AI API (aiplatform.googleapis.com) in that Google Cloud project.";
  if (refusal.permission) return `Grant ${refusal.permission} (the Vertex AI User role has it) to the service account saved on the Portkey provider, ${what}.`;
  return "Check the service account saved on the Portkey Vertex AI provider: its key may be revoked or expired.";
}

function guardrailAdvice(refusal: { debug: boolean }): string {
  return refusal.debug
    ? "Your organization requires request logging: turn the log switch on (magpie's Options for this plugin, or log in its config.json)."
    : "It is your organization's policy, not a failure: sending it again is denied again. Portkey's logs name the guardrail that fired.";
}

function quote(quoted: string): string {
  return quoted ? ` ${quoted}` : "";
}

// For the model list: refused, the catalog stands in and the user is told
// what would make the list work. Anything else is only reported.
export function modelListRefusal(status: number, body: unknown): string {
  const refusal = readGatewayRefusal(status, body);
  if (refusal.kind === "unknown") return `${refusalLine(refusal)}. Chat is unaffected; the built-in catalog stays.`;
  if (refusal.kind === "blocked") return `${refusalLine(refusal)}. The built-in catalog stays. ${blockedAdvice(refusal.code)}`;
  if (refusal.kind === "guardrail") return `${refusalLine(refusal)}. The built-in catalog stays. ${guardrailAdvice(refusal)}`;
  const advice = refusal.kind === "gcp"
    ? `${gcpAdvice(refusal, "or list the models by hand in config.json")}`
    : refusal.kind === "anthropic"
      ? "Check the service account saved on the Portkey Vertex AI provider."
      : refusal.status === 412
      ? "Raise or wait for the budget of this API key or provider."
      : "Check that the API key may list models (the completions.write scope) and that the provider slug belongs to the key's workspace.";
  return `${refusalLine(refusal)}. Chat may be unaffected; the built-in catalog stays. ${advice}`;
}

// For the request itself. Nothing is returned for a failure that is no
// refusal the gateway owns: the SDK's own account of it is then the better one.
export function requestRefusal(status: number, body: unknown): string | undefined {
  const refusal = readGatewayRefusal(status, body);
  if (refusal.kind === "unknown") return undefined;
  if (refusal.kind === "blocked") return `${refusalLine(refusal)}. ${blockedAdvice(refusal.code)}`;
  if (refusal.kind === "guardrail") return `${refusalLine(refusal)}. ${guardrailAdvice(refusal)}`;
  if (refusal.kind === "anthropic") {
    return `${refusalLine(refusal)}. Check that the service account saved on the Portkey Vertex AI provider may use Claude on Vertex (the Vertex AI User role) and that the model is enabled in Model Garden.`;
  }
  const advice = refusal.kind === "gcp"
    ? gcpAdvice(refusal, "in the project and location this account names")
    : refusal.status === 412
      ? "Raise or wait for the budget of this API key or provider."
      : "Check the API key's scopes and that the provider slug belongs to the key's workspace.";
  return `${refusalLine(refusal)}. ${advice}`;
}

// What of a body may be shown: the GCP project in Google's resource names is
// left out (an error message gets copied into chats), and so is all but the
// start of a long one, such as a proxy's HTML error page.
const BODY_SHOWN = 500;
export function redact(text: string): string {
  return text.replace(/projects\/[^/\s"'`)]+/g, "projects/<project>");
}
function shortBody(text: string): string {
  const flat = redact(text).replace(/\s+/g, " ").trim();
  return flat.length > BODY_SHOWN ? `${flat.slice(0, BODY_SHOWN)}… (${flat.length - BODY_SHOWN} more characters)` : flat;
}

export function formatError(error: unknown): string {
  // The SDK reports an error Vertex sends inside the stream as a plain
  // object (message, type: the gRPC status, statusCode), not as an Error.
  if (error instanceof Error || (error && typeof error === "object" && typeof (error as { message?: unknown }).message === "string")) {
    const apiError = error as Error & { responseBody?: unknown; statusCode?: number; type?: unknown };
    const responseBody =
      typeof apiError.responseBody === "string"
        ? apiError.responseBody
        : apiError.responseBody === undefined
          ? undefined
          : JSON.stringify(apiError.responseBody);
    const message = redact(apiError.message || "API request failed");
    const type = typeof apiError.type === "string" && !message.startsWith(apiError.type) ? apiError.type : undefined;
    return [
      type ? `Vertex ${type}: ${message}` : message,
      apiError.statusCode ? `(HTTP ${apiError.statusCode})` : undefined,
      responseBody ? shortBody(responseBody) : undefined,
    ]
      .filter(Boolean)
      .join(" ");
  }
  if (typeof error === "string") return error;
  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
}
