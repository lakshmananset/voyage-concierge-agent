.PHONY: install lint format typecheck test eval run-api run-web run-mcp docker-build tf-validate security-check

PYTHON ?= python3
PYTEST ?= pytest
RUFF ?= ruff
MYPY ?= mypy

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(RUFF) check voyage_concierge app tests evals deployment
	$(RUFF) format --check voyage_concierge app tests evals deployment

format:
	$(RUFF) format voyage_concierge app tests evals deployment
	$(RUFF) check --fix voyage_concierge app tests evals deployment

typecheck:
	$(MYPY) voyage_concierge app evals

test:
	$(PYTEST) -v --cov=voyage_concierge --cov=app --cov-report=term-missing

eval:
	$(PYTHON) -m evals.run_evals

run-api:
	uvicorn app.server:fastapi_app --host 0.0.0.0 --port 8080 --reload

run-web:
	adk web .

run-mcp:
	$(PYTHON) -m voyage_concierge.mcp_server.travel_catalog_server

docker-build:
	docker build -t voyage-concierge-agent:local .

tf-validate:
	terraform -chdir=deployment/terraform fmt -check -recursive
	terraform -chdir=deployment/terraform init -backend=false
	terraform -chdir=deployment/terraform validate

security-check:
	$(PYTHON) -c "import pathlib, re, sys; pats=[r'AIza[0-9A-Za-z_-]{20,}', r'sk-[0-9A-Za-z]{20,}', r'ghp_[0-9A-Za-z]{20,}', r'-----BEGIN (?:RSA |EC )?PRIVATE KEY-----']; hits=[]; [hits.append((str(p), pat)) for p in pathlib.Path('.').rglob('*') if p.is_file() and '.venv' not in p.parts and '.git' not in p.parts and p.suffix in {'.py','.md','.yml','.yaml','.tf','.json','.toml','.example'} and (txt:=p.read_text(errors='ignore')) for pat in pats if re.search(pat, txt) and p.name not in {'test_plugins_and_observability.py','telemetry.py','Makefile'}]; print('Security check:', 'CLEAN' if not hits else hits); sys.exit(1 if hits else 0)"
