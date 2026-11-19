PYTHON ?= python3
CONFIG ?= projet.local.json
.PHONY: help check all test test-rails
help:
	$(PYTHON) lancer.py --help
check:
	$(PYTHON) lancer.py pipeline --config "$(CONFIG)" --stage check
all:
	$(PYTHON) lancer.py pipeline --config "$(CONFIG)" --stage all
test:
	$(PYTHON) lancer.py tester --profil inference
test-rails:
	$(PYTHON) lancer.py tester --profil rails
