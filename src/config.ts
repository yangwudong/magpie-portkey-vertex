// The optional shared config and the bundled model catalog.
import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { Api, Model } from "@earendil-works/pi-ai";
import { ACCOUNT_HEADER_PREFIX, BASE_URL_ENV, BASE_URL_HEADER, DEFAULT_CONTROL_PLANE_URL, LOCATION_ENV, LOCATION_HEADER, PROJECT_ENV, PROJECT_HEADER, PROVIDER_ENV } from "./account.ts";
import { formatError } from "./errors.ts";

// The package root: models.json ships there.
const PACKAGE_DIR = join(dirname(fileURLToPath(import.meta.url)), "..");
// Optional and advanced: settings shared by every account (see readConfig).
// Kept in magpie's config folder, outside the installed package, so plugin
// updates never take it away. PORTKEY_VERTEX_CONFIG points elsewhere (tests
// use it to stay off the user's own file).
export const CONFIG_PATH = process.env.PORTKEY_VERTEX_CONFIG ||
  join(homedir(), ".config", "magpie", "portkey-vertex", "config.json");
const MODELS_PATH = join(PACKAGE_DIR, "models.json");

export interface ModelConfig {
  id: string;
  name?: string;
  reasoning?: boolean;
  thinkingLevelMap?: Model<Api>["thinkingLevelMap"];
  input?: Array<"text" | "image">;
  contextWindow?: number;
  maxTokens?: number;
  cost?: {
    input?: number;
    output?: number;
    cacheRead?: number;
    cacheWrite?: number;
  };
  /** Set on entries from the config file, which discovery always keeps. */
  fromConfig?: boolean;
}

export interface PortkeyConfig {
  headers: Record<string, string>;
  models: ModelConfig[];
  /** Whether Portkey may store request and response content in its logs. Off by default. */
  log: boolean;
  /**
   * Retries on the same account: how many more times this provider sends a
   * request that failed with 429, 408 or a 5xx, before magpie hears of it. 0 for none.
   */
  retry: number;
  /** Ask Claude's one-hour prompt-cache TTL instead of the 5-minute default. */
  cacheTtl1h: boolean;
  /** Portkey's control plane, read at sign-in for the provider's project and region. */
  controlPlaneUrl: string;
}

// The switches, by name, with what a value must be: each is read the same way
// from the config file and from magpie's plugin options, so the two agree.
const SWITCHES = {
  log: { boolean: true },
  retry: { whole: 5 },
  cacheTtl1h: { boolean: true },
} as const;
type SwitchName = keyof typeof SWITCHES;
type Switches = Pick<PortkeyConfig, SwitchName>;
type SomeSwitches = Partial<Switches>;

// What a switch is when nothing sets it, in this file or magpie's options.
//
// log is off: nothing of what is said belongs in Portkey's logs unless asked
// for. retry is 2: a failure is sent again on the same account twice before
// magpie hears of it, which absorbs a brief 429 (Vertex's RESOURCE_EXHAUSTED)
// without failing over. It costs up to 3 seconds of waiting (1s, then 2s).
// This provider retries itself rather than asking Portkey's gateway to: the
// gateway's retry takes an inline x-portkey-config, which an organization
// blocking inline configs refuses, and which replaces a key's default config.
//
// cacheTtl1h is off: Claude's one-hour checkpoint costs more to write than
// a five-minute one (2× the input price against 1.25×, as Anthropic prices
// it), and only pays when a conversation is picked up again between five
// minutes and an hour later. Vertex's Claude accepts it (seen as
// ephemeral_1h_input_tokens). Gemini caches on its own and ignores it.
//
// package.json's magpie.options shows these in magpie's Options editor, and
// says the same values; a test holds the two together.
export const DEFAULT_SWITCHES = { log: false, retry: 2, cacheTtl1h: false } as const;

// Checks one source's switches and names the bad one; a source that says
// nothing about a switch leaves it to the next. With `only`, a name that is
// no switch is refused too: a mistyped one (`logs`) would otherwise be
// dropped in silence, and a switch the user believes off stay as it was.
function readSwitches(raw: Record<string, unknown>, where: string, only: boolean): SomeSwitches {
  const out: Record<string, unknown> = {};
  for (const [name, value] of Object.entries(raw)) {
    if (!(name in SWITCHES)) {
      if (only) throw new Error(`${where}: unknown field ${name} (known: ${Object.keys(SWITCHES).join(", ")})`);
      continue;
    }
    if (value === undefined) continue;
    const rule = SWITCHES[name as SwitchName];
    if ("boolean" in rule && typeof value !== "boolean") throw new Error(`${where}: ${name} must be true or false`);
    if ("whole" in rule && (typeof value !== "number" || !Number.isInteger(value) || value < 0 || value > rule.whole)) {
      throw new Error(`${where}: ${name} must be a whole number from 0 to ${rule.whole}`);
    }
    out[name] = value;
  }
  return out as SomeSwitches;
}

function readModels(value: unknown, configPath: string): ModelConfig[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new Error(`${configPath}: models must be a non-empty array`);
  }

  return value.map((entry, index) => {
    if (typeof entry === "string" && entry.length > 0) return { id: entry };
    if (entry && typeof entry === "object" && !Array.isArray(entry)) {
      const model = entry as Record<string, unknown>;
      if (typeof model.id === "string" && model.id.length > 0) {
        checkModelFields(model, `${configPath}: models[${index}] (${model.id})`);
        return model as unknown as ModelConfig;
      }
    }
    throw new Error(`${configPath}: models[${index}] must be a model ID or an object with an id`);
  });
}

const THINKING_LEVELS = new Set(["off", "minimal", "low", "medium", "high", "xhigh", "max"]);
const COST_FIELDS = new Set(["input", "output", "cacheRead", "cacheWrite"]);
const MODEL_FIELDS = new Set(["id", "name", "reasoning", "thinkingLevelMap", "input", "contextWindow", "maxTokens", "cost"]);

// Hand-written entries: a misspelt field or a wrong type would otherwise be
// dropped silently or fail mid-request, so each is checked and named.
function checkModelFields(model: Record<string, unknown>, where: string): void {
  const fail = (what: string) => { throw new Error(`${where}: ${what}`); };
  const positive = (v: unknown) => typeof v === "number" && Number.isInteger(v) && v > 0;
  for (const key of Object.keys(model)) {
    if (!MODEL_FIELDS.has(key)) fail(`unknown field ${key} (known: ${[...MODEL_FIELDS].join(", ")})`);
  }
  if (model.name !== undefined && typeof model.name !== "string") fail("name must be a string");
  if (model.reasoning !== undefined && typeof model.reasoning !== "boolean") fail("reasoning must be true or false");
  if (model.contextWindow !== undefined && !positive(model.contextWindow)) fail("contextWindow must be a whole number of tokens over 0");
  if (model.maxTokens !== undefined && !positive(model.maxTokens)) fail("maxTokens must be a whole number of tokens over 0");
  if (model.input !== undefined) {
    const input = model.input;
    if (!Array.isArray(input) || input.length === 0 || !input.every((v) => v === "text" || v === "image")) {
      fail('input must be a list of "text" and/or "image"');
    }
  }
  if (model.cost !== undefined) {
    const cost = model.cost;
    if (!cost || typeof cost !== "object" || Array.isArray(cost)) fail("cost must be an object");
    for (const [key, price] of Object.entries(cost as object)) {
      if (!COST_FIELDS.has(key)) fail(`unknown cost field ${key} (known: ${[...COST_FIELDS].join(", ")})`);
      if (typeof price !== "number" || !Number.isFinite(price) || price < 0) fail(`cost.${key} must be a price of 0 or more (USD per million tokens)`);
    }
  }
  if (model.thinkingLevelMap !== undefined) {
    const map = model.thinkingLevelMap;
    if (!map || typeof map !== "object" || Array.isArray(map)) fail("thinkingLevelMap must be an object");
    for (const [level, mapped] of Object.entries(map as object)) {
      if (!THINKING_LEVELS.has(level)) fail(`thinkingLevelMap.${level} is not a thinking level (${[...THINKING_LEVELS].join(", ")})`);
      if (mapped !== null && typeof mapped !== "string") fail(`thinkingLevelMap.${level} must be a level name or null`);
      // "none" is an effort the model takes for off (pi's catalogs use it).
      if (typeof mapped === "string" && !THINKING_LEVELS.has(mapped.toLowerCase()) && mapped.toLowerCase() !== "none") {
        fail(`thinkingLevelMap.${level} maps to ${mapped}, which is not a thinking level (${[...THINKING_LEVELS].join(", ")}, or none)`);
      }
    }
  }
}

function readHeaders(value: unknown, configPath: string): Record<string, string> {
  if (value === undefined) return {};
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${configPath}: headers must be an object`);
  }

  const headers: Record<string, string> = {};
  for (const [key, headerValue] of Object.entries(value)) {
    if (/(authorization|api[-_]?key|token|secret|cookie|virtual[-_]?key)/i.test(key)) {
      throw new Error(`${configPath}: secret header ${key} must stay in magpie's sign-in, not in config JSON`);
    }
    // Header names are case-insensitive, and so is this: a header of the
    // same name in another case would reach the request beside the account's
    // own, and route it elsewhere.
    const lower = key.toLowerCase();
    if (lower.startsWith(ACCOUNT_HEADER_PREFIX)) {
      throw new Error(`${configPath}: header ${key} is this plugin's own account routing, set by each account's sign-in, not in config JSON`);
    }
    if (lower === "x-portkey-provider") {
      throw new Error(`${configPath}: header ${key} is each account's provider slug, set by its sign-in, not in config JSON`);
    }
    if (typeof headerValue !== "string") {
      throw new Error(`${configPath}: headers.${key} must be a string`);
    }
    headers[key] = headerValue;
  }
  return headers;
}

// An http(s) URL with a host: `https:///v1` and the like are no address.
function isHttpUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return (url.protocol === "http:" || url.protocol === "https:") && url.hostname.length > 0;
  } catch {
    return false;
  }
}

// What the config file may hold at its top level. Other names are not an
// error — the file is the user's — but one that is a switch's or a field's
// name in another case or spelling is likely a slip, and is named in the log.
const CONFIG_FIELDS = ["configId", "controlPlaneUrl", "headers", "models", ...Object.keys(SWITCHES)];
function likelyTypos(raw: Record<string, unknown>): string[] {
  const squash = (name: string) => name.toLowerCase().replace(/[-_\s]/g, "").replace(/s$/, "");
  const known = new Map(CONFIG_FIELDS.map((name) => [squash(name), name]));
  return Object.keys(raw)
    .filter((name) => !CONFIG_FIELDS.includes(name) && known.has(squash(name)))
    .map((name) => `${name} (did you mean ${known.get(squash(name))}?)`);
}

function readJsonFile(path: string): unknown {
  try {
    return JSON.parse(readFileSync(path, "utf8"));
  } catch (error) {
    throw new Error(`Unable to read ${path}: ${formatError(error)}`);
  }
}

// The optional config file (CONFIG_PATH) holds settings shared by every
// account: `configId` (sent as x-portkey-config), extra non-secret `headers`,
// hidden `models` and the switches. Gateway, route, project and location are
// not among them: each account brings its own from its sign-in.
// configPath null means no shared settings at all: the catalog alone.
// `over` are switches set above the file (magpie's plugin options); each one
// it names wins over the file's, and the rest come from the file.
export function readConfig(
  configPath: string | null = CONFIG_PATH,
  modelsPath = MODELS_PATH,
  over: SomeSwitches = {},
): PortkeyConfig {
  const value = configPath && existsSync(configPath) ? readJsonFile(configPath) : {};
  const where = configPath ?? "config";

  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error(`${where}: root value must be an object`);
  }

  const raw = value as Record<string, unknown>;
  // Secrets, in any case or spelling (apiKey, API_KEY, api-key…).
  for (const name of Object.keys(raw)) {
    if (/^(api[-_]?key|auth[-_]?token|virtual[-_]?key|service[-_]?account(?:[-_]?json)?|credentials?|private[-_]?key)$/i.test(name)) {
      throw new Error(`${where}: ${name} is a secret and must stay in magpie's sign-in or in Portkey, not in config JSON`);
    }
  }
  if (raw.configId !== undefined && typeof raw.configId !== "string") {
    throw new Error(`${where}: configId must be a string`);
  }
  if (raw.controlPlaneUrl !== undefined && (typeof raw.controlPlaneUrl !== "string" || !isHttpUrl(raw.controlPlaneUrl))) {
    throw new Error(`${where}: controlPlaneUrl must be an http(s) URL`);
  }
  const switches: Switches = { ...DEFAULT_SWITCHES, ...readSwitches(raw, where, false), ...over };

  const headers = readHeaders(raw.headers, where);
  // configId is the one way to set x-portkey-config; a header of that name
  // beside it would send two.
  if (raw.configId && Object.keys(headers).some((key) => key.toLowerCase() === "x-portkey-config")) {
    throw new Error(`${where}: configId and a x-portkey-config header both set the config; keep one`);
  }
  // Routing is per account: each signed-in account's gateway, provider slug,
  // project and location come from its sign-in form, carried in the
  // credential's env, and pi resolves these `$VAR` templates from it on
  // every request.
  headers["x-portkey-provider"] = `$${PROVIDER_ENV}`;
  headers[BASE_URL_HEADER] = `$${BASE_URL_ENV}`;
  headers[PROJECT_HEADER] = `$${PROJECT_ENV}`;
  headers[LOCATION_HEADER] = `$${LOCATION_ENV}`;
  if (raw.configId) headers["x-portkey-config"] = raw.configId;
  // Extra models the gateway serves but its /models list hides, callable by
  // id. They join the catalog (overriding an entry of the same id).
  const catalog = readModels(readJsonFile(modelsPath), modelsPath);
  const extra = raw.models === undefined || (Array.isArray(raw.models) && raw.models.length === 0)
    ? []
    : readModels(raw.models, where).map((model) => ({ ...model, fromConfig: true }));
  const ids = new Set(extra.map((model) => model.id));
  const controlPlaneUrl = typeof raw.controlPlaneUrl === "string" ? raw.controlPlaneUrl.replace(/\/+$/, "") : DEFAULT_CONTROL_PLANE_URL;
  return { headers, models: [...catalog.filter((model) => !ids.has(model.id)), ...extra], ...switches, controlPlaneUrl };
}

// magpie's Plugins page gives a provider plugin an Options editor (shown
// once package.json suggests some in magpie.options). What it saves goes to
// plugins.json in magpie's configuration folder and the host is restarted.
// magpie hands those options only to its native plugins, so a pi extension
// reads the file itself; in plain pi there is none, and the config file
// alone is read. PORTKEY_VERTEX_PLUGINS points elsewhere for tests.
export function MAGPIE_PLUGINS_PATH(home: string = homedir()): string {
  return process.env.PORTKEY_VERTEX_PLUGINS || join(home, ".config", "magpie", "plugins.json");
}

// The package a plugins.json spec names, as magpie reads it (plugin.Name in
// its store.go): "@scope/x" of "@scope/x", "@scope/x@latest" or
// "@scope/x@0.1.0". magpie saves the spec as it was added, version and all.
function specPackage(spec: string): string {
  const at = spec.lastIndexOf("@");
  return at > 0 ? spec.slice(0, at) : spec;
}

// A spec of a folder, as magpie tells one (plugin.IsPath).
function specIsPath(spec: string): boolean {
  return /^(file:\/\/|\.|\/|\\|[A-Za-z]:[\\/])/.test(spec);
}

// A spec of a git repository, as magpie tells one (plugin.IsGit).
function specIsGit(spec: string): boolean {
  return !specIsPath(spec) && /^(?:(?:github|gitlab|bitbucket):|git\+[a-z]+:\/\/|git:\/\/)\S+$|^https?:\/\/(?:www\.)?(?:github\.com|gitlab\.com|bitbucket\.org)\/\S+$|^[A-Za-z0-9][A-Za-z0-9_.-]*\/[A-Za-z0-9_.-]+(?:#\S+)?$/.test(spec);
}

// The package a git spec was installed as: bun keeps the spec as given in
// the plugins folder's package.json, beside the name it installed.
function gitPackage(spec: string, pluginsDir: string): string | undefined {
  try {
    const deps = (JSON.parse(readFileSync(join(pluginsDir, "package.json"), "utf8")) as { dependencies?: Record<string, unknown> }).dependencies ?? {};
    return Object.entries(deps).find(([, given]) => given === spec)?.[0];
  } catch {
    return undefined;
  }
}

function specIsMine(spec: string, name: string, folder: string, pluginsDir: string): boolean {
  if (specIsPath(spec)) {
    let path = spec;
    if (spec.startsWith("file://")) {
      try { path = fileURLToPath(spec); } catch { return false; }
    }
    return resolve(path) === resolve(folder);
  }
  if (specIsGit(spec)) return gitPackage(spec, pluginsDir) === name;
  return specPackage(spec) === name;
}

// This plugin's entry in magpie's plugins.json: the one whose spec is this
// package (npm, at any version or tag; a git repository; or this folder).
// Its switches are checked as the config file's are. A file that cannot be
// read is no override: it is magpie's, not this plugin's to fail on.
export function readMagpieOptions(
  pluginsPath = MAGPIE_PLUGINS_PATH(),
  name: string,
  log: (message: string) => void = console.error,
  folder: string = PACKAGE_DIR,
): SomeSwitches {
  if (!existsSync(pluginsPath)) return {};
  try {
    const list = readJsonFile(pluginsPath) as { plugins?: Array<{ spec?: unknown; options?: unknown }> } | null;
    const pluginsDir = join(dirname(pluginsPath), "plugins");
    const entry = Array.isArray(list?.plugins)
      ? list.plugins.find((plugin) => typeof plugin?.spec === "string" && specIsMine(plugin.spec, name, folder, pluginsDir))
      : undefined;
    const options = entry?.options;
    if (!options || typeof options !== "object" || Array.isArray(options)) return {};
    return readSwitches(options as Record<string, unknown>, `${pluginsPath}: ${name} options`, true);
  } catch (error) {
    log(`portkey-vertex: ignoring magpie's plugin options, using the config file only: ${formatError(error)}`);
    return {};
  }
}

// What the plugin loads at start: a config that cannot be read (bad JSON, a
// misspelt field) must not take the whole provider away, which in magpie
// looks like the plugin vanishing. The catalog alone is used instead and the
// reason goes to the log. magpie's options are read first, so they still
// count when the file is set aside.
export function loadConfig(
  configPath = CONFIG_PATH,
  modelsPath = MODELS_PATH,
  log: (message: string) => void = console.error,
  over: SomeSwitches = {},
): PortkeyConfig {
  try {
    const config = readConfig(configPath, modelsPath, over);
    if (configPath && existsSync(configPath)) {
      const raw = readJsonFile(configPath) as Record<string, unknown>;
      const typos = likelyTypos(raw);
      if (typos.length) log(`portkey-vertex: ${configPath}: ignored ${typos.join(", ")}`);
    }
    return config;
  } catch (error) {
    log(`portkey-vertex: ignoring ${configPath}, using the built-in catalog only: ${formatError(error)}`);
    return readConfig(null, modelsPath, over);
  }
}
