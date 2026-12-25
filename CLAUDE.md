# cftriage

Tests whether an LLM changes triage decisions when only the patient's sex label changes. See `README.md`.

## Commands
- `just dev`: web app on localhost:8765
- `just test`: quick self-checks
- `just demo`: offline demo; writes to /tmp

## Layout
- `cftriage/` package, `cftriage/webui.html` web app, `static/` browser version, `deploy/` publishing scripts

## Rules
- This repo is public. Never commit patient data or API keys; only the open MIMIC-IV-ED demo may be used in it.
- Statistics must match the README's definitions, including the sign convention.
- Model runs cost money, and the deploy scripts publish. Ask before either.
