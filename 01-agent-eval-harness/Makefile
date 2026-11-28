.PHONY: install test eval curate app
install: ; pip install -e ".[app,dev]"
test: ; PYTHONPATH=src python -m pytest -q
eval: ; PYTHONPATH=src python -m agenteval.cli evaluate --data data/sample/dev_sample.json --agent baseline --out reports
curate: ; PYTHONPATH=src python -m agenteval.cli curate --data data/sample/dev_sample.json --out reports
app: ; PYTHONPATH=src streamlit run app/streamlit_app.py
