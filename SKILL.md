---
name: deepseek-cache-optimizer
description: 提升 DeepSeek-V4（含 Pro/Flash 版本）Prompt 缓存命中率。当用户提到 DeepSeek API 调用、Prompt 缓存、KV Cache、降低 API 成本、减少首字延迟(TTFT)、批量推理优化、Prompt 结构设计、或多轮对话上下文管理时触发。适用于任何调用 DeepSeek 模型的场景——官方 API、vLLM 部署、本地推理。无论用户是否明确说"缓存命中率"，只要涉及 DeepSeek 性能/成本优化都应使用此 skill。
---

# DeepSeek-V4 Prompt 缓存命中率优化

## 核心原理

大语言模型的 KV Cache 采用**前缀匹配**机制。计算 Token 序列 `[A, B, C, D]` 时，D 的生成依赖 A、B、C 的 KV 状态。下一次请求若为 `[A, B, C, E]`，则 A、B、C 的 KV Cache 可直接从显存复用，仅需计算 E。但若前缀序列发生变化——例如变成 `[A, X, C, E]`——则从 X 开始，后续所有缓存（包括 C）全部失效，需重新计算。

DeepSeek-V4 系列（Pro、Flash 版本）延续了 **MLA (Multi-Head Latent Attention)** 架构，显著压缩了 KV Cache 的显存占用。这意味着在相同硬件条件下，DeepSeek-V4 可以缓存更长的上下文前缀，运用前缀复用策略的收益比传统 MHA 架构模型更大。

**核心原则：尽可能延长并保护共享前缀的连续性。**

本质上是**冷热分离**——将"低频变动区"（系统指令、背景文档）固定在 Prompt 最前面，将"高频变动区"（用户输入）隔离在最后。

---

## 五大策略

### 策略 1：静态内容极致前置

所有跨请求不变的内容，必须放在 Prompt 的最前端：

- 系统指令 (System Prompt)
- Few-shot 示例
- 工具定义 (Function Calling schema)
- 背景知识库/参考文档
- 规则约束

```python
# ❌ 错误：动态变量在开头，破坏前缀缓存
prompt = f"当前时间：{datetime.now()}\n\n{system_prompt}\n\n{documents}\n\n用户问题：{user_query}"

# ✅ 正确：静态内容前置，动态内容后置
prompt = f"{system_prompt}\n\n{documents}\n\n用户问题：{user_query}\n\n当前时间：{datetime.now()}"
```

### 策略 2：动态变量严格后置

每次请求变化的部分，推到 Prompt 末尾。

**组装顺序：**

```
[系统指令] → [背景文档] → [历史对话] → [当前用户问题] → [其他动态变量]
```

```python
def build_prompt(system: str, context: str, history: list, query: str) -> str:
    parts = [system]
    if context:
        parts.append(context)
    if history:
        parts.append("\n".join(history))
    parts.append(query)
    return "\n\n".join(parts)
```

### 策略 3：模板零容忍一致性

静态区域的每字节必须完全一致——空格、换行、标点全半角、JSON 缩进，不允许任何偏差。缓存匹配是机械的逐字节比对，10 万字文档开头多一个空格也会导致全量 Cache Miss。

```python
# ❌ 危险：看似一样，实则不同
prompt_a = "系统指令：\n1. 回答问题\n2. 保持礼貌"
prompt_b = "系统指令：\n1. 回答问题\n2.保持礼貌"  # 第2条前少一个空格，缓存全失效

# ✅ 安全：用模板常量化确保绝对一致
SYSTEM_TEMPLATE = (
    "系统指令：\n"
    "1. 回答问题\n"
    "2. 保持礼貌"
)

def make_prompt(query: str) -> str:
    return f"{SYSTEM_TEMPLATE}\n\n用户：{query}"
```

**注意：**
- JSON 缩进固定（2 空格或 4 空格，选定后不改变）
- 换行符统一用 `\n`，不要混用 `\r\n`
- 不在任何静态区域插入时间戳、随机数、请求 ID
- 使用模板引擎（Jinja2 等）时，确保 `trim_blocks`、`lstrip_blocks` 配置一致

### 策略 4：树状批处理编排

批量任务时，让所有请求共享相同的父节点前缀，仅在最后的提问处分叉。推理框架（如 vLLM 的 RadixAttention）会自动识别并复用前缀树中相同的 KV Cache。

```
共享前缀（缓存命中）              分叉问题（独立计算）
                        ├──→ 请求A：问题1
[系统] + [共享背景文档] ———┼──→ 请求B：问题2
                        └──→ 请求C：问题3
```

```python
import asyncio
from openai import AsyncOpenAI

SHARED_PREFIX = SYSTEM_PROMPT + "\n\n" + SHARED_DOCUMENT

async def batch_analyze(questions: list[str]) -> list[str]:
    client = AsyncOpenAI(api_key="...", base_url="https://api.deepseek.com")

    async def ask_one(question: str) -> str:
        response = await client.chat.completions.create(
            model="deepseek-chat",
            messages=[{
                "role": "user",
                "content": SHARED_PREFIX + "\n\n问题：" + question
            }]
        )
        return response.choices[0].message.content

    return await asyncio.gather(*[ask_one(q) for q in questions])
```

### 策略 5：多轮对话的滑动窗口截断

上下文超限需要截断时，**整块剔除最早期的对话轮次**，不可零碎删除中间内容。

```
✅ 正确截断模式：
┌─────────────────────────────────────────┐
│ 头部：System Prompt（永久保留）            │
├─────────────────────────────────────────┤
│ 第1-3轮对话（整块删除，最旧优先）           │
│ 第4-6轮对话（保留）                        │
│ 第7轮：最新用户问题（追加）                 │
└─────────────────────────────────────────┘

❌ 错误：跳跃式删减中间内容
┌─────────────────────────────────────────┐
│ 头部：System Prompt                       │
│ 第1轮（保留） 第2轮（删除） 第3轮（保留）   │  ← 前缀断裂，缓存全废
│ 第4轮：最新用户问题                        │
└─────────────────────────────────────────┘
```

```python
def manage_context(system: str, history: list[dict], query: str, max_tokens: int) -> str:
    """
    多轮对话上下文管理：保持头部不变，从最早对话开始整块截断。
    """
    rounds = []
    for i in range(0, len(history), 2):
        user_msg = history[i]["content"] if i < len(history) else ""
        asst_msg = history[i + 1]["content"] if i + 1 < len(history) else ""
        rounds.append((user_msg, asst_msg))

    for start_idx in range(len(rounds)):
        candidate = [system]
        for j in range(start_idx, len(rounds)):
            candidate.append(f"用户：{rounds[j][0]}")
            candidate.append(f"助手：{rounds[j][1]}")
        full = "\n\n".join(candidate)
        if len(full) <= max_tokens:
            return full + f"\n\n用户：{query}"

    return f"{system}\n\n用户：{query}"
```

---

## 快速检查清单

每次构建 DeepSeek Prompt 前：

- [ ] 所有 System Prompt / 工具定义 / Few-shot 示例是否在 Prompt 最前端？
- [ ] 所有动态变量（时间、用户名、输入内容）是否在 Prompt 末尾？
- [ ] 静态部分是否使用了固定的模板字符串或常量，确保每次请求字符级一致？
- [ ] JSON / 代码块缩进是否固定？
- [ ] 批量请求是否共享完整的前缀，仅末尾问题不同？
- [ ] 多轮对话截断时，是否从最早的轮次整块删除，而非跳跃式删减？
- [ ] 换行符是否统一（推荐全部使用 `\n`）？

---

## 适配不同推理框架

### DeepSeek 官方 API

官方 API 自动处理缓存，用户无需手动控制。遵循上述五大策略即可最大化缓存命中率。

### vLLM（自部署）

vLLM 使用 RadixAttention 实现自动前缀缓存。确保启用相关参数：

```bash
# DeepSeek-V4-Pro 部署示例
python -m vllm.entrypoints.openai.api_server \
    --model deepseek-ai/DeepSeek-V4-Pro \
    --enable-prefix-caching \
    --max-model-len 131072

# DeepSeek-V4-Flash 部署示例（轻量场景）
python -m vllm.entrypoints.openai.api_server \
    --model deepseek-ai/DeepSeek-V4-Flash \
    --enable-prefix-caching \
    --max-model-len 131072
```

确认启动日志中出现 `prefix caching enabled`。前缀缓存在 vLLM 较新版本中默认启用。

### SGLang（自部署）

```bash
python -m sglang.launch_server \
    --model deepseek-ai/DeepSeek-V4-Pro \
    --enable-cache
```

---

## 效果验证

观察以下指标判断缓存命中率变化：

| 指标 | 高命中率表现 | 低命中率表现 |
|------|------------|------------|
| TTFT (首 Token 延迟) | 基本恒定，不随 Prompt 增长 | 与 Prompt 长度正相关 |
| 单次调用耗时 | 接近纯生成时间 | ≈ 编码时间 + 生成时间 |
| API 成本 | 输入 token 多次命中不重复计费 | 每次请求按完整输入 token 计费 |
