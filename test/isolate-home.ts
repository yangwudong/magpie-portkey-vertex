// Tests never read the user's own files: neither the config
// (~/.config/magpie/portkey-vertex/config.json) nor magpie's plugin list
// (~/.config/magpie/plugins.json). Both point at files that do not exist
// before index.ts loads.
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.PORTKEY_VERTEX_CONFIG = join(tmpdir(), "portkey-vertex-no-such-config.json");
process.env.PORTKEY_VERTEX_PLUGINS = join(tmpdir(), "portkey-vertex-no-such-plugins.json");

// Tests replay Gemini 3 tool calls without a thoughtSignature on purpose
// (another model's turn, a transcript from elsewhere), and the AI SDK warns
// of each. That warning, and only that one, is expected here; any other
// still reaches the output, so a new one is not hidden.
type Warning = { type: string; message?: string; feature?: string; details?: string };
const EXPECTED = /without a `thoughtSignature`/;
(globalThis as { AI_SDK_LOG_WARNINGS?: unknown }).AI_SDK_LOG_WARNINGS = ({ warnings, provider, model }: { warnings: Warning[]; provider: string; model: string }) => {
  for (const warning of warnings) {
    const text = warning.message ?? warning.details ?? warning.feature ?? JSON.stringify(warning);
    if (!EXPECTED.test(text)) console.warn(`AI SDK Warning (${provider} / ${model}): ${text}`);
  }
};
