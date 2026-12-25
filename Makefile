.PHONY: setup validate eda train test run api web

PYTHON ?= python

setup:
	$(PYTHON) -m pip install -r requirements.txt
	cd web && npm install

validate:
	$(PYTHON) -m src.validate

eda:
	$(PYTHON) -m src.eda

train:
	$(PYTHON) -m src.validate
	$(PYTHON) -m src.eda
	$(PYTHON) -m src.train
	$(PYTHON) -m src.evaluate

test:
	$(PYTHON) -m pytest -v

api:
	$(PYTHON) -m uvicorn api.main:app --host 127.0.0.1 --port 8000

web:
	cd web && npm run dev

run:
	@echo "Starting FastAPI on http://127.0.0.1:8000 and Vite on http://127.0.0.1:5173"
	($(PYTHON) -m uvicorn api.main:app --host 127.0.0.1 --port 8000) & \
	(cd web && npm run dev) & \
	wait
