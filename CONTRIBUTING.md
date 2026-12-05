# Contributing to `dofbot-agent`

Contributions are welcome! Please follow these guidelines to keep the robotics control loop safe, deterministic, and easy to integrate across AI harnesses.

## Development Setup
```bash
git clone https://github.com/shaansai48-cmyk/dofbot-agent.git
cd dofbot-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Tests (No Robot Hardware Required)
All tests run cleanly offline against the built-in 6-DOF simulator and a local mock MJPEG server:
```bash
python -m unittest discover -v -s tests
ruff check dofbotagent tests
```

## Guidelines
1. **Never bypass L3 Safety Guardrails:** Every new motion command must route through `SafetyGuardrailEngine.audit()`.
2. **Keep core dependencies lightweight:** GPU (`torch`, `ultralytics`, `onnxruntime-gpu`) and LLM (`ollama`, `google-genai`) packages must remain optional extras with clean fallbacks.
3. **Preserve MCP compatibility:** Keep `dofbot-mcp` stdout strictly clean JSON-RPC 2.0 (logs to stderr only) and add unit tests in `tests/test_mcp_server.py` for any new MCP tools.
4. **Never commit secrets or model binaries:** `.env`, `*.onnx`, `*.pt`, and face images must remain untracked.
