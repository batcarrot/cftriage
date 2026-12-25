# List commands
default:
    @just --list

# Web app on localhost:8765
dev:
    .venv/bin/python -m cftriage serve

# Quick self-checks
test:
    .venv/bin/python -m tests.test_basics

# Offline demo; writes to /tmp
demo:
    .venv/bin/python -m cftriage demo --out /tmp/cftriage-demo
