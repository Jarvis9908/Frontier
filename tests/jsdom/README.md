# jsdom 无头验收（HTML 报告）

`verify_report.js` 在 Node.js + jsdom 环境中加载生成的
`trace_report.html`，模拟用户操作（切 tab、点表格行、播放、拖滑块），
断言无运行时错误、各页面数据正确、tab 显隐正常。

## 安装依赖

```bash
npm install
```

（`node_modules/` 已被 .gitignore 忽略；CI 上执行 `npm ci`。）

## 手动运行

```bash
node verify_report.js <path/to/trace_report.html>
```

所有检查输出 `PASS/FAIL`，任一失败时进程退出码为 1。

## 限制

jsdom 不渲染像素：Canvas 绘图用 no-op stub 替代，因此视觉、动画流畅度和
真实缩放手感仍需在浏览器中人工确认。该测试用于快速回归 JS 逻辑与 DOM 行为。
