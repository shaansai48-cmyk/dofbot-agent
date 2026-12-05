# Security & Physical Robotics Safety Policy

## Physical Safety Notice
`dofbot-agent` sends real-time motion commands to a physical 6-DOF robotic arm (Yahboom DOFBOT).
- Always keep the workspace around the arm clear before enabling tracking or running multi-joint poses.
- Never disable or bypass the deterministic L3 Safety Guardian (`dofbotagent/domain/guardrails.py`).
- Verify `dofbot_estop` (`/estop` or `Space` in `dofbot-vision`) works before unattended operation.
- Do **not** expose TCP port `6000` or HTTP port `6500` on untrusted or public networks — Yahboom's `YahboomArm.py` server has no authentication layer and is intended for private LAN use only.

## Reporting a Vulnerability
If you discover a security or safety vulnerability (e.g., guardrail bypass, unsafe protocol framing, or credential leakage):
1. Do **not** open a public issue with exploit details.
2. Report privately via GitHub Security Advisories or contact the maintainer directly.
3. Include reproduction steps, affected version, and expected vs. actual behavior.
