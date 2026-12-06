PYTHON ?= python
IMAGE_NAME ?= yubi-bond-pricer

.PHONY: run test bench docker-run

run:
	$(PYTHON) -m src.cli

test:
	$(PYTHON) -m pytest

bench:
	$(PYTHON) -m src.benchmark --size 1000

docker-run:
	docker build -t $(IMAGE_NAME) .
	docker run --rm $(IMAGE_NAME)
