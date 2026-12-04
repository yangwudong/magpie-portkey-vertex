# magpie-portkey-vertex

[magpie](https://github.com/yetone/magpie) 的供应商插件：通过 [Portkey](https://portkey.ai) 使用 Google Vertex AI。一个账号同时支持 **Gemini** 和 **Claude**，两者都经 Portkey 的透传路由、用各自的原生协议通信。插件基于 [`@ai-sdk/google-vertex`](https://www.npmjs.com/package/@ai-sdk/google-vertex)，magpie（经 pi 包桥接）和 [pi](https://github.com/earendil-works/pi) 都能用。

供应商 id 是 **`portkey-vertex`**。

English documentation: [README.md](./README.md)

## 请求怎么走

| 模型 | 网关 `/v1` 之后的路径 | 协议 |
| --- | --- | --- |
| `gemini-*` | `/v1beta1/projects/{p}/locations/{l}/publishers/google/models/{id}:streamGenerateContent?alt=sse` | Gemini `generateContent` |
| `anthropic.claude-*` | `/v1/projects/{p}/locations/{l}/publishers/anthropic/models/{id}:streamRawPredict` | Anthropic Messages |

Portkey 去掉网关地址里的 `/v1`，把剩下的路径发到 provider 所在区域的 Google 域名，并用 provider 的服务账号认证。Portkey key 只放在 `x-portkey-api-key` 里，插件不发送 `Authorization`。

## 功能

- **Gemini**：thought signature 留在它原来所在的那一段（文本、思考、工具调用）上，只回放给生成它的同一个模型；经过 magpie 的 Anthropic 桥接也不会丢，所以 Gemini 3 的工具循环不会报 400。Gemini 3 及以后用 `thinkingLevel` 控制思考，2.5 用 `thinkingBudget`，思考摘要以流式输出。Gemini 的隐式缓存计为缓存读取。
- **Claude**：按请求的强度（`low` 到 `max`）做自适应思考，以摘要形式流式输出。带签名的思考和被屏蔽（redacted）的思考都能回放。系统提示词和对话末尾各打一个缓存断点，可选 1 小时 TTL。
- 文本、图片、流式工具调用和工具结果都支持，工具结果可以带图片，失败的工具也能回传。
- 统计 input、output、reasoning、缓存读取和缓存写入的 token，按目录价格计费。
- 登录只问网关、provider slug、API key 和选填的名称；GCP 项目和区域从 Portkey provider 自动读取。
- 模型列表就是该 provider 在 Model Catalog 里允许的模型，只保留能对话的那些。
- 报错会说明是谁拒绝的、为什么：Portkey 预算或 scope 不够、Google IAM 权限缺失（不显示项目名）、API 未启用、组织只允许使用已保存的 provider 或配置、护栏拦截、Vertex 安全过滤、Claude 拒答。每条报错都带 Portkey trace id。
- `429`、`408`、`5xx` 会在同一账号上重试，这样该账号的缓存不会丢。

## 登录前

在 Portkey 的 **Model Catalog → Add Provider** 里添加 **Google Vertex AI**：上传服务账号 JSON，选好区域。服务账号需要 `roles/aiplatform.user` 角色。在 provider 上放行你要用的 Gemini 和 Claude 模型，插件列出的就是这些模型。

## 安装与登录

```sh
magpie plugin add @jack-yang/magpie-portkey-vertex
```

登录（Providers 页，或 `magpie plugin login portkey-vertex`）要填四项：

1. **网关地址**：以 `/v1` 结尾，留空表示 `https://api.portkey.ai/v1`。
2. **Provider slug**：要带 `@`，形如 `@your-vertex-provider`。
3. **API key**：Portkey key。
4. **账号名称**（选填）。

登录时，插件用同一个 key 调用 Portkey 控制面的 `GET /v1/providers/{slug}`，读取该 provider 的 GCP 项目和区域。如果这个 provider 存在但没有这两个值，就改用这个 key 能看到的第一个带值的 Vertex provider，并提示用的是哪个；Portkey 不认识的 slug（比如拼错）不会借用别的。都读不到时，表单才会让你手动填，并说明读不到的原因。

```sh
magpie claude portkey-vertex/gemini-4-neon
magpie claude portkey-vertex/anthropic.claude-opus-5-5
```

## 配置

有三个开关，对所有账号生效。优先级：magpie 的 **Options** > 配置文件 > 默认值。

- `log`（默认 `false`）：是否允许 Portkey 保存请求和响应的内容。关闭时每个请求都带 `x-portkey-debug: false`；token、成本和延迟照常记录。
- `retry`（默认 `2`，范围 `0`–`5`）：遇到 `429`、`408`、`5xx` 时在同一账号上再试几次，间隔先 1 秒、再 2 秒，遵守 Retry-After；如果要求等一分钟以上，就不等了。
- `cacheTtl1h`（默认 `false`）：把 Claude 的缓存断点保留 1 小时，而不是 5 分钟。写入价是 input 价的 2 倍（5 分钟的是 1.25 倍），所以只有在一小时内会回到同一段对话时才划算。Gemini 不受这个开关影响。

配置文件 `~/.config/magpie/portkey-vertex/config.json` 里还可以写：

- `configId`：作为 `x-portkey-config` 发送。
- `headers`：额外的非机密请求头。
- `models`：始终列出的额外模型 id。
- `controlPlaneUrl`：自托管 Portkey 控制面的地址。

配置文件里不能写机密（任何大小写和写法都会被拒绝），也不能写每个账号自己的路由头（`x-portkey-provider`、`x-portkey-account-*`）。像拼错的开关名（`logs`、`cacheTTL1h`）会在 magpie 日志里提示。

请求的 `timeoutMs` 限制的是"没有动静"的时长：等回复的时间，以及流里两次输出之间的间隔。持续输出的长回答不会被截断。

## 开发

```sh
bun install --ignore-scripts
bun run check
MAGPIE_SOURCE_DIR=/tmp/magpie bun test test/magpie.test.ts
bun scripts/live.ts   # 实测，读取 .env（见 .env.example），输出里的网关、key、项目都会打码
```

Portkey 在这条路由上的具体行为、每条结论的出处和实测结果，见 [docs/portkey-reference.md](docs/portkey-reference.md)。

## 致谢

账号处理、配置分层和机密防护沿用 [magpie-portkey-bedrock](https://github.com/yangwudong/magpie-portkey-bedrock)。

## 许可

MIT
