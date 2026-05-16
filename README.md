# DeepSeek Cache Optimizer

提升 DeepSeek-V4（Pro/Flash）模型 Prompt 缓存命中率的 Claude Code Skill。

## 功能

帮助你在调用 DeepSeek-V4 系列模型时，通过优化 Prompt 结构最大化 KV Cache 命中率，从而：

- 降低 API 调用成本
- 减少首 Token 延迟（TTFT）
- 提升批量推理吞吐量

## 五大核心策略

1. **静态内容极致前置** — System Prompt、工具定义、背景文档放最前面
2. **动态变量严格后置** — 用户问题、时间戳等变动内容放末尾
3. **模板零容忍一致性** — 静态部分逐字节完全一致
4. **树状批处理编排** — 共享前缀 + 末尾分叉，复用前缀树缓存
5. **滑动窗口截断** — 多轮对话整块删除最早轮次，保护头部缓存

## 安装

### Claude Code

将 `.skill` 文件放到 `~/.claude/skills/` 目录：

```bash
cp deepseek-cache-optimizer.skill ~/.claude/skills/
```

或者直接用 skill 源文件：

```bash
mkdir -p ~/.claude/skills/deepseek-cache-optimizer
cp SKILL.md ~/.claude/skills/deepseek-cache-optimizer/
```

## 触发条件

当你提到以下内容时，此 skill 自动激活：

- DeepSeek API 调用优化
- Prompt 缓存 / KV Cache
- API 成本过高 / 首字延迟大
- 批量推理 / 多轮对话上下文管理

## 适用场景

- DeepSeek 官方 API（deepseek-chat）
- vLLM / SGLang 自部署
- 任何 DeepSeek-V4-Pro / DeepSeek-V4-Flash 的调用场景

## 原理

基于 DeepSeek MLA 架构的 KV Cache 前缀匹配机制。缓存按 Token 序列从前往后匹配，一旦前缀出现差异，后续所有缓存失效。本 skill 通过冷热分离策略最大化共享前缀长度。
