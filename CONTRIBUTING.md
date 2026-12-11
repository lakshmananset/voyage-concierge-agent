# Contributing to Voyage Concierge Agent

1. Fork the repository and create a feature branch from `main`.
2. Install development dependencies: `pip install -e ".[dev]"`.
3. Follow the strict synthetic-data rule — never commit API keys, credentials, or real user data.
4. Run all local quality checks before opening a pull request:
   ```bash
   make lint
   make typecheck
   make test
   make eval
   make security-check
   ```
