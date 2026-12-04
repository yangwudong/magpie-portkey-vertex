// Accounts: the sign-in form, its credential, and per-account routing.
import type { OAuthLoginCallbacks } from "@earendil-works/pi-ai";

// A signed-in account carries its own gateway routing next to its key. The
// values live in the credential (magpie's plugin-auth.json, never tracked
// files) and reach each request as `options.env`, where pi resolves the
// `$VAR` header templates below per account. The gateway, project and
// location ride along as courier headers (ACCOUNT_HEADER_PREFIX) that
// streamSimple reads and strips before anything is sent.
export const BASE_URL_ENV = "PORTKEY_BASE_URL";
export const PROVIDER_ENV = "PORTKEY_PROVIDER";
export const PROJECT_ENV = "VERTEX_PROJECT";
export const LOCATION_ENV = "VERTEX_LOCATION";
export const ACCOUNT_HEADER_PREFIX = "x-portkey-account-";
export const BASE_URL_HEADER = `${ACCOUNT_HEADER_PREFIX}base-url`;
export const PROJECT_HEADER = `${ACCOUNT_HEADER_PREFIX}vertex-project`;
export const LOCATION_HEADER = `${ACCOUNT_HEADER_PREFIX}vertex-location`;
const FAR_FUTURE = 4_102_444_800_000; // 2100-01-01: no refresh is ever due.

// A login form's answers: what magpie's sign-in dialog asked, one field at a time.
export interface PortkeyAccountForm {
  baseUrl: string;
  provider: string;
  project: string;
  location: string;
  apiKey: string;
  /** The name magpie lists the account under: the user's alias, else one derived from the key. */
  name: string;
}

// The account name when the user gives no alias: enough of the key to tell
// accounts apart at a glance without showing it. Portkey keys often share a
// prefix, so both ends are kept — a prefix alone would give two accounts the
// same name, and magpie takes two sign-ins of one name for one account.
export function keyName(apiKey: string): string {
  if (apiKey.length <= 8) return "API key";
  return `API key ${apiKey.slice(0, 4)}…${apiKey.slice(-4)}`;
}

// Decodes an account's credential back into the form that created it.
export function accountFormOf(credential: unknown): PortkeyAccountForm | undefined {
  const record = credential && typeof credential === "object" ? (credential as Record<string, unknown>) : undefined;
  if (!record) return undefined;
  const env = record.env && typeof record.env === "object" ? (record.env as Record<string, string>) : undefined;
  const key = typeof record.access === "string" && record.access ? record.access : undefined;
  const baseUrl = env?.[BASE_URL_ENV];
  const provider = env?.[PROVIDER_ENV];
  const project = env?.[PROJECT_ENV];
  const location = env?.[LOCATION_ENV];
  if (!key || !baseUrl || !provider || !project || !location) return undefined;
  const name = typeof record.accountId === "string" && record.accountId ? record.accountId : keyName(key);
  return { baseUrl, provider, project, location, apiKey: key, name };
}

// OAuthCredentials keeps `access` (the key) and any extra fields; `env`
// rides the credential so pi resolves the header templates with it on every
// request of this account. `accountId` is what magpie names the account by —
// and how it recognises a sign-in to an account it already has: signing in
// again under the same name updates that account instead of adding one.
export function formToCredentials(form: PortkeyAccountForm) {
  return {
    access: form.apiKey,
    refresh: form.apiKey,
    expires: FAR_FUTURE,
    accountId: form.name,
    env: {
      [BASE_URL_ENV]: form.baseUrl,
      [PROVIDER_ENV]: form.provider,
      [PROJECT_ENV]: form.project,
      [LOCATION_ENV]: form.location,
    },
  };
}

// Resolves `$VAR` header templates against an account's env map, as pi's
// provider layer does. A header whose template the env cannot answer is
// left out rather than sent as its own `$VAR` text.
export function resolveTemplateHeaders(headers: Record<string, string>, env: Record<string, string> | undefined): Record<string, string> {
  const resolved: Record<string, string> = {};
  for (const [key, value] of Object.entries(headers)) {
    let missing = false;
    const text = value.replace(/\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?/g, (_whole, name: string) => {
      const found = env?.[name];
      if (!found) missing = true;
      return found ?? "";
    });
    if (!missing) resolved[key] = text;
  }
  return resolved;
}

// Headers without the account couriers: those are this plugin's own, read
// before a request and never sent.
export function withoutCouriers(headers: Record<string, string>): Record<string, string> {
  return Object.fromEntries(Object.entries(headers).filter(([key]) => !key.toLowerCase().startsWith(ACCOUNT_HEADER_PREFIX)));
}

// Portkey's passthrough route is `{gateway}/v1/…`: the gateway drops the
// leading /v1 and sends the rest to the region host of the saved Vertex
// provider. A base URL without it reaches no route at all, so it is refused
// at sign-in rather than at the first request.
export function normalizeBaseUrl(value: string): string {
  const url = value.trim().replace(/\/+$/, "");
  let parsed: URL | undefined;
  try { parsed = new URL(url); } catch {}
  if (!parsed || (parsed.protocol !== "http:" && parsed.protocol !== "https:") || !parsed.hostname) {
    throw new Error(`The base URL must be an http:// or https:// address, not ${value}`);
  }
  if (!/\/v1$/.test(url)) {
    throw new Error(`The base URL must end in /v1, Portkey's gateway route (for example https://api.portkey.ai/v1), not ${value}`);
  }
  return url;
}

// Where the account's Vertex calls go: the GCP project and region of the
// saved Portkey provider. They are part of the Vertex path the request is
// sent on and must be the provider's own: the gateway picks the region host
// from the saved provider and takes the path from the request, and Google
// refuses a path whose location does not match its host.
export interface VertexRoute {
  project: string;
  location: string;
  /** Set when the route is another provider's, the slug's own having none. */
  borrowedFrom?: string;
}

// Portkey's control plane, where saved providers can be read with the same
// key (Retrieve Provider, GET /providers/{slug}). It is not the gateway: a
// gateway answers /v1/* by passing it to the provider. Self-hosted control
// planes set controlPlaneUrl in the config file.
export const DEFAULT_CONTROL_PLANE_URL = "https://api.portkey.ai/v1";

// A provider's route, as Retrieve Provider reports it: the region in
// model_config.vertexRegion, the project in the service account's
// project_id (as the gateway itself reads it) or in vertexProjectId for a
// provider saved with a project instead. The service account's private key
// is masked in the response, and nothing but these two values is kept.
function routeOf(provider: unknown): VertexRoute | undefined {
  const config = (provider as { model_config?: Record<string, unknown> } | undefined)?.model_config;
  if (!config || typeof config !== "object") return undefined;
  const account = config.vertexServiceAccountJson as { project_id?: unknown } | undefined;
  const project = typeof account?.project_id === "string" && account.project_id ? account.project_id : config.vertexProjectId;
  const location = config.vertexRegion;
  if (typeof project !== "string" || !project || typeof location !== "string" || !location) return undefined;
  return { project, location: location.toLowerCase() };
}

// Reads the account's route from the control plane: the provider the slug
// names, and failing that the first Vertex provider the key can see that
// has both values — but only when the slug's own provider exists: a slug
// Portkey does not know (a typo) borrows nothing, as another provider's
// project would send every request where it does not belong. A borrowed
// route says whose it is. At most MAX_LOOKUPS providers are read, so a
// workspace with many does not hold the sign-in up. Returns the reasons when
// nothing answers, so the form can say why it asks.
const MAX_LOOKUPS = 5;
export async function lookupVertexRoute(
  controlPlane: string,
  slug: string,
  apiKey: string,
  send: typeof fetch = globalThis.fetch,
): Promise<VertexRoute | { failed: string[] }> {
  const base = controlPlane.replace(/\/+$/, "");
  const failed: string[] = [];
  const get = async (path: string): Promise<unknown> => {
    const response = await send(`${base}${path}`, { headers: { "x-portkey-api-key": apiKey }, signal: AbortSignal.timeout(15_000) });
    if (!response.ok) throw new Error(`GET ${path.replace(/\?.*$/, "")} answered ${response.status}`);
    return await response.json();
  };
  const name = slug.replace(/^@/, "");
  try {
    const own = routeOf(await get(`/providers/${encodeURIComponent(name)}`));
    if (own) return own;
    failed.push(`provider ${slug} has no Vertex project and region`);
  } catch (error) {
    failed.push(`${slug}: ${(error as Error).message}`);
    // No such provider: nothing to borrow for it.
    if (/answered 404$/.test((error as Error).message)) return { failed };
  }
  try {
    const list = await get("/providers") as { data?: Array<{ slug?: unknown; provider?: unknown; ai_provider_name?: unknown }> };
    const vertex = (list?.data ?? []).filter((provider): provider is { slug: string } =>
      (provider.provider ?? provider.ai_provider_name) === "vertex-ai" && typeof provider.slug === "string" && provider.slug !== name);
    for (const provider of vertex.slice(0, MAX_LOOKUPS)) {
      try {
        const route = routeOf(await get(`/providers/${encodeURIComponent(provider.slug)}`));
        if (route) return { ...route, borrowedFrom: `@${provider.slug}` };
      } catch {}
    }
    failed.push("no other Vertex provider of this key has a project and region");
  } catch (error) {
    failed.push((error as Error).message);
  }
  return { failed };
}

// The sign-in form magpie renders in its dialog: each onPrompt is one GUI
// input, asked and answered in turn; no browser, no extra confirmation — the
// last answer saves the account. Three fields route the account; the
// fourth, an optional name, only labels it in magpie's lists.
//
// The project and region are not asked: they are read from Portkey's
// control plane with the account's own key (lookupVertexRoute). Only when
// that fails are they asked for, with the reason.
//
// Placeholders never show another account's values. Only the base URL has a
// default (Portkey's public gateway).
//
// magpie's bridge restarts a login that has already finished when the front
// end asks the method again, and the front end does ask again right after the
// last answer, before it authorizes. So after the last answer the login
// announces progress and stays in flight a moment longer: the front end's
// next round then finds it still running and waits instead of restarting it.
const FINISH_HOLD_MS = 1_000;
const DEFAULT_BASE_URL = "https://api.portkey.ai/v1";
const PROVIDER_EXAMPLE = "@your-vertex-provider";

export interface LoginOptions {
  controlPlaneUrl?: string;
  fetch?: typeof fetch;
  /** How long the login stays in flight after its last answer (see above). */
  finishHoldMs?: number;
}

export async function portkeyLoginForm(callbacks: OAuthLoginCallbacks, options: LoginOptions = {}): Promise<PortkeyAccountForm> {
  const ask = async (message: string, placeholder: string) =>
    (await callbacks.onPrompt({ message, placeholder })).trim();

  const baseUrl = normalizeBaseUrl((await ask("Portkey gateway base URL", DEFAULT_BASE_URL)) || DEFAULT_BASE_URL);
  const provider = await ask("Portkey provider slug (x-portkey-provider)", PROVIDER_EXAMPLE);
  if (!provider) {
    throw new Error("A provider slug is required: your Vertex AI provider's slug in Portkey's Model Catalog, written @your-vertex-provider");
  }
  // A plain name (vertex-ai) is no saved provider: it asks for inline
  // credentials, which this plugin never sends, and a saved-only
  // organization refuses it outright.
  if (!/^@[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(provider)) {
    throw new Error(`The provider slug is a Model Catalog slug, written with its @ (for example @your-vertex-provider), not ${provider}`);
  }
  const apiKey = await ask("Portkey API key", "pk-…");
  if (!apiKey) throw new Error("A Portkey API key is required");

  callbacks.onProgress?.("Reading the Vertex project and region from Portkey…");
  let route = await lookupVertexRoute(options.controlPlaneUrl ?? DEFAULT_CONTROL_PLANE_URL, provider, apiKey, options.fetch)
    .catch((error: unknown) => ({ failed: [(error as Error).message] }));
  if ("failed" in route) {
    const why = `Portkey did not say (${route.failed.join("; ")})`;
    const project = await ask(`Google Cloud project ID of the Portkey provider — ${why}`, "my-gcp-project");
    if (!/^[A-Za-z0-9][A-Za-z0-9.:_-]*$/.test(project)) {
      throw new Error("A Google Cloud project ID is required: the one the Portkey Vertex AI provider is set up with");
    }
    const location = (await ask("Vertex AI region of the Portkey provider", "us-central1, us, eu or global")).toLowerCase();
    if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(location)) {
      throw new Error("A Vertex AI region is required, such as us-central1, us, eu or global: the one the Portkey Vertex AI provider is set up with");
    }
    route = { project, location };
  } else if (route.borrowedFrom) {
    callbacks.onProgress?.(`${provider} has no Vertex project and region; using those of ${route.borrowedFrom}`);
  }

  const derived = keyName(apiKey);
  const name = (await ask("Account name (optional, leave empty to use part of the key)", derived)) || derived;

  callbacks.onProgress?.("Saving the Portkey account…");
  await new Promise((resolve) => setTimeout(resolve, options.finishHoldMs ?? FINISH_HOLD_MS));
  return { baseUrl, provider, project: route.project, location: route.location, apiKey, name };
}
