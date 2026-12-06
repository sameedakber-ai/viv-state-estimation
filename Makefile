# One command reproduces everything: `make all`.
# The imported VIV data (data/viv/, 818 MB) is a release asset of this repository:
# `make data` downloads it (gh CLI) or re-imports it from a local viv-digital-twin
# checkout (V2_REPO=/path/to/viv-digital-twin). Its SHA-256 manifest is committed.

UV     ?= uv
VSE    := $(UV) run --frozen vse
CONFIG ?= configs/default.yaml
ARGS   := --config $(CONFIG)

.PHONY: all sync data e0 e1 e2 e3 e4 report check-docs test lint format

all: data e0 e1 e2 e3 e4 report

sync:
	$(UV) sync --frozen

data: sync          ## download (or re-import) the VIV data and check its SHA-256 manifest
	$(UV) run --frozen python scripts/fetch_data.py

e0: sync            ## v2 reproduction gate and toy validations (PBDW, latent-SDE VI)
	$(VSE) e0 $(ARGS)

e1: sync            ## PBDW field reconstruction of the wake
	$(VSE) e1 $(ARGS)

e2: sync            ## latent-SDE stochastic ROMs (fully learned, hybrid) against v2
	$(VSE) e2 $(ARGS)

e3: sync            ## combined twin (latent SDE in time + PBDW in space) against v2
	$(VSE) e3 $(ARGS)

e4: sync            ## identifiability of Ur below lock-in
	$(VSE) e4 $(ARGS)

report: sync        ## figures, results/summary.json, docs consistency check
	$(VSE) report $(ARGS)
	$(VSE) check-docs $(ARGS)

check-docs: sync
	$(VSE) check-docs $(ARGS)

test: sync          ## unit tests and toy end-to-end tests (no VIV data needed)
	$(UV) run --frozen pytest

lint: sync
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .

format: sync
	$(UV) run --frozen ruff format .
