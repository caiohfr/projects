PYTHON ?= python3
DEV := $(PYTHON) scripts/dev.py

.PHONY: help setup doctor run test test-fast lint format-check build verify-artifacts verify-ml lock verify clean

help:
	$(DEV) help

setup:
	$(DEV) --venv .venv setup

doctor:
	$(DEV) --venv .venv doctor --verify-pins

run:
	$(DEV) --venv .venv run

test:
	$(DEV) --venv .venv test

test-fast:
	$(DEV) --venv .venv test-fast

lint:
	$(DEV) --venv .venv lint

format-check:
	$(DEV) --venv .venv format-check

build:
	$(DEV) --venv .venv build

verify-artifacts:
	$(DEV) --venv .venv verify-artifacts

verify-ml:
	$(DEV) --venv .venv verify-ml

lock:
	$(DEV) --venv .venv lock

verify:
	$(DEV) --venv .venv verify

clean:
	$(DEV) clean build dist egg-info pytest-cache
