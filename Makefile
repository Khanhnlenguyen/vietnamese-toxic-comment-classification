.PHONY: install test lint serve train site

install:           ## Cài gói cùng công cụ phát triển
	pip install -e ".[api,dev,train]"

test:
	pytest -q

lint:
	ruff format src scripts tests api && ruff check --fix src scripts tests api

serve:             ## Chạy API và trang web tại http://localhost:8000
	uvicorn api.main:app --reload

train:             ## Chạy lại toàn bộ thực nghiệm (khoảng 2 giờ trên CPU 2 nhân có AMX)
	python scripts/make_splits.py
	python scripts/audit_leakage.py
	python scripts/train_teacher.py
	python scripts/train_student.py --no-distill
	python scripts/train_student.py
	python scripts/evaluate_all.py
	$(MAKE) site

site:              ## Dựng lại số liệu và hình cho web, README
	python scripts/build_site_data.py
	python scripts/make_figures.py
