# GEMINI.md — Antigravity & Gemini CLI Workspace Guide

Read [AGENTS.md](./AGENTS.md) for universal architecture and safety rules.

## Antigravity Plugin & MCP Usage
- This repository includes a native Antigravity plugin bundle under `.agents/plugins/dofbot-agent/` containing:
  - `plugin.json` — plugin manifest
  - `mcp_config.json` — registers the `dofbot-mcp` stdio server
  - `rules/AGENTS.md` — physical safety rules
  - `skills/dofbot-control/SKILL.md` — progressive-disclosure robotics runbook
- To test MCP tools without moving real hardware, set `"DOFBOT_DRY_RUN": "true"` in `mcp_config.json`.
- For real-time visual tracking + live HUD window, run `dofbot-vision --host $DOFBOT_HOST --find --greet`.
