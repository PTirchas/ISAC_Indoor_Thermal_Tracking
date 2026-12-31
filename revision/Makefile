PYTHON ?= ../.venv/bin/python
export PYTHONPATH := $(CURDIR):$(abspath ../experiment/src)
export ISAC_CONFIG_ROOT := $(abspath ../experiment/configs)
export PYTHONDONTWRITEBYTECODE := 1
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MKL_NUM_THREADS := 1
export MPLBACKEND := Agg

.PHONY: test
test:
	$(PYTHON) -m unittest discover -s tests -v
