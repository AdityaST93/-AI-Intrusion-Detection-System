.PHONY: data train test dashboard clean
data:
	python -m ai_ids.data
train:
	python -m ai_ids.train
test:
	python -m pytest -q
dashboard:
	streamlit run app/dashboard.py
clean:
	rm -rf __pycache__ .pytest_cache */__pycache__
