export DATABASE_URL ?= postgresql://app:app-dev-only@127.0.0.1:55104/app
PY = ./venv/bin/python
BASE = http://127.0.0.1:8104

bootstrap:      ## local virtualenv + database container
	python3 -m venv venv && ./venv/bin/pip install -q -r requirements-dev.txt
	docker compose up -d db
seed:           ## migrate and load the synthetic world (no-op if already seeded)
	$(PY) -m be.seed --if-empty
dev:            ## API with reload on :8104, jobs run by a local worker
	($(PY) -m core.jobs be.api &) && $(PY) -m uvicorn be.api:app --reload --port 8104
test:
	$(PY) -m pytest --cov=be --cov=core --cov-report=term-missing
demo:           ## the full stack in Docker, then the six-step scenario against it
	docker compose up --build -d --wait && $(PY) -m core.scenario $(BASE)
load-test:
	$(PY) -m core.loadtest $(BASE) acme-operator-demo 32 10 "GET /v1/buildings" "GET /v1/faults" "GET /v1/buildings/$(shell curl -s -H "Authorization: Bearer acme-operator-demo" "$(BASE)/v1/buildings?name=Harbor+Tower" | python3 -c "import sys,json; print(json.load(sys.stdin)['items'][0]['id'])")/state"
reset:          ## drop all data (volume included)
	docker compose down -v
.PHONY: bootstrap seed dev test demo load-test reset
