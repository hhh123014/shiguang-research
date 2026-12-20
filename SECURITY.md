# 安全政策

## 支持范围

仅维护 `main` 分支的最新版本。这是本机单用户应用，不支持公网部署、多用户隔离或生产使用。

## 报告安全问题

请不要在公开 issue 中披露漏洞利用细节或任何真实凭据。请使用 GitHub 仓库页面的 **Security → Advisories → Report a vulnerability** 私下提交，说明影响范围、复现步骤和最小证据。不要在截图、日志或测试样本中包含 `DEEPSEEK_API_KEY`、`TAVILY_API_KEY` 或本机 `.env` 内容。

## 密钥与数据

- 密钥只放在本机 `.env` 或系统环境变量，`.env` 被 [.gitignore](.gitignore) 忽略；只提交空模板 [.env.example](.env.example)。
- 若误提交密钥，立即到服务商控制台作废并轮换，不要只删除文件或提交历史。
- 示例请求可能发出真实搜索或模型请求并计费；只有明确同意时才设置 `confirm_search=true` 或 `confirm_cost=true`。服务只监听 `127.0.0.1`，不要直接暴露到公网。
