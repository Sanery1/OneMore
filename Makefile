PYTHON ?= python

.PHONY: freeze-check test-freeze test-bench test rescue-baseline ablate-key mechanism-bench summary diff

freeze-check:
	$(PYTHON) -X utf8 -m bench.cli freeze-check

test-freeze:
	$(PYTHON) -X utf8 -m pytest tests/test_eval_freeze.py -q

test-bench:
	$(PYTHON) -X utf8 -m pytest tests/test_eval_freeze.py tests/test_bench_stats.py -q

test:
	$(PYTHON) -X utf8 -m pytest -q

rescue-baseline:
	$(PYTHON) -X utf8 -m bench.cli rescue-baseline

ablate-key:
	$(PYTHON) -X utf8 -m bench.cli ablate-key

mechanism-bench:
	$(PYTHON) -X utf8 -m bench.cli mechanism-bench

summary:
	$(PYTHON) -X utf8 -m bench.cli summary $(RUN)

diff:
	$(PYTHON) -X utf8 -m bench.cli diff $(A) $(B)
