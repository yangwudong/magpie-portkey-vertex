// Tests never read the user's own files: neither the config
// (~/.config/magpie/portkey-vertex/config.json) nor magpie's plugin list
// (~/.config/magpie/plugins.json). Both point at files that do not exist
// before index.ts loads.
import { tmpdir } from "node:os";
import { join } from "node:path";

process.env.PORTKEY_VERTEX_CONFIG = join(tmpdir(), "portkey-vertex-no-such-config.json");
process.env.PORTKEY_VERTEX_PLUGINS = join(tmpdir(), "portkey-vertex-no-such-plugins.json");
