.PHONY: setup run ui test eval

setup:
	conda env create -f environment.yml
	@echo "Next: conda activate llm-guardrails"
	@echo "Then: cp .env.example .env  (fill in ANTHROPIC_API_KEY)"

run:
	uvicorn app.main:app --reload --port 8001

ui:
	streamlit run ui/dashboard.py

test:
	python -m pytest tests/ -v

eval:
	python eval/evaluate.py
