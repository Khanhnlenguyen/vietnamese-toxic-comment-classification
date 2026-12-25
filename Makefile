.PHONY: install test e2e lint serve train site screens extension

install:           ## Cài gói cùng công cụ phát triển
	pip install -e ".[api,dev,train,figures]"

test:
	pytest -q --ignore=tests/e2e

e2e:               ## Thử trang web và tiện ích trong Chromium (cần pip install playwright)
	pytest -q tests/e2e

lint:
	ruff format src scripts tests api && ruff check --fix src scripts tests api

serve:             ## Chạy API và trang web tại http://localhost:8000
	uvicorn api.main:app --reload

train:             ## Chạy lại toàn bộ thực nghiệm (khoảng 4 giờ trên CPU 2 nhân có AMX)
	python scripts/make_splits.py --refresh
	python scripts/audit_leakage.py
	python scripts/train_teacher.py --name a --pool vihos --epochs 2
	python scripts/train_teacher.py --name b --pool all --epochs 3
	python scripts/train_student.py --no-distill
	python scripts/train_student.py
	python scripts/evaluate_all.py
	$(MAKE) site

site:              ## Dựng lại số liệu và hình cho web, README
	python scripts/build_site_data.py
	python scripts/make_diagrams.py
	jupyter nbconvert --to notebook --execute --inplace notebooks/Phien_ban_4_Truc_quan.ipynb
	python scripts/make_banner.py

screens:           ## Chụp lại ảnh và GIF trang web cho README (cần Chromium)
	python scripts/make_screens.py

extension:         ## Đóng gói tiện ích trình duyệt vào web/
	python scripts/build_extension.py
