// Portkey Vertex: Google Vertex AI's Gemini and Claude through a Portkey
// gateway's passthrough route, as a pi provider. Each module holds one concern; this file only registers it.
import { readFileSync } from "node:fs";
import type { Api } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { formToCredentials, portkeyLoginForm } from "./src/account.ts";
import { loadConfig, readMagpieOptions } from "./src/config.ts";
import { discoverGatewayModels, toProviderModels } from "./src/models.ts";
import { createPortkeyStream } from "./src/stream.ts";

export { accountFormOf, keyName, lookupVertexRoute, normalizeBaseUrl, type PortkeyAccountForm } from "./src/account.ts";
export { CONFIG_PATH, DEFAULT_SWITCHES, MAGPIE_PLUGINS_PATH, loadConfig, readConfig, readMagpieOptions, type PortkeyConfig } from "./src/config.ts";
export { discoverGatewayModels, isChatModel, toProviderModels, type GatewayModelContext } from "./src/models.ts";
export { createPortkeyStream, vertexBaseUrl } from "./src/stream.ts";

const PROVIDER_ID = "portkey-vertex";
const API_ID = "portkey-vertex-ai-sdk" as Api;
// This package's own name, as its entry in magpie's plugins.json is titled;
// read from package.json, so the two cannot drift.
const PACKAGE_NAME = (JSON.parse(readFileSync(new URL("./package.json", import.meta.url), "utf8")) as { name: string }).name;

// Every request goes to its own account's gateway, so the provider has no
// endpoint of its own. pi still wants one to register with; this one is never
// meant to be contacted — `.invalid` (RFC 2606) resolves nowhere, and a
// request reaching streamSimple without an account gateway is refused before
// its key could be sent anywhere else.
const UNROUTED_BASE_URL = "https://account-gateway.invalid/v1";

export default function portkeyVertexExtension(pi: ExtensionAPI): void {
  const over = readMagpieOptions(undefined, PACKAGE_NAME);
  const config = loadConfig(undefined, undefined, console.error, over);
  const models = toProviderModels(config.models, config.headers);

  pi.registerProvider(PROVIDER_ID, {
    name: "Portkey Vertex",
    baseUrl: UNROUTED_BASE_URL,
    api: API_ID,
    headers: config.headers,
    models,
    streamSimple: createPortkeyStream(config.headers, config),
    async refreshModels(context) {
      return await discoverGatewayModels(config, context);
    },
    oauth: {
      name: "Portkey Vertex AI gateway",
      async login(callbacks) {
        return formToCredentials(await portkeyLoginForm(callbacks, { controlPlaneUrl: config.controlPlaneUrl }));
      },
      // A Portkey key never expires on its own; nothing to renew. The far
      // future expiry keeps pi's refresh path from ever running.
      async refreshToken(credentials) {
        return credentials;
      },
      getApiKey(credentials) {
        return String((credentials as { access?: string }).access ?? "");
      },
    },
  });
}
