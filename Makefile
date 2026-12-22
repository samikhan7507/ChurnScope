.PHONY: setup train api web test e2e up

setup:            ## install deps and train the model on the real dataset
	cd backend && pip install -r requirements-dev.txt && python -m churnscope.train

train:
	cd backend && python -m churnscope.train

api:              ## API on http://localhost:8000
	cd backend && python -m flask --app wsgi run --port 8000

web:              ## frontend on http://localhost:8080
	cd frontend && python3 -m http.server 8080

test:
	cd backend && python -m pytest -q
	cd frontend && node --test

e2e:              ## needs: pip install playwright && playwright install chromium
	python e2e/ui_smoke.py

up:
	docker compose up --build
