# graph-digitizer developer targets

PY ?= python3
LF_PY ?= 3.10  # newest Python supported by the pinned mmcv-full/mmdet 2.x stack

.PHONY: install test lint typecheck check lineformer-env lineformer-weights

install:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m pytest tests/unit tests/contract -q

lint:
	ruff check src tests

typecheck:
	$(PY) -m mypy

check: lint typecheck test

# ---------------------------------------------------------------------------
# LineFormer isolated environment.
# LineFormer (vendor/lineformer, git submodule) pins torch 1.13 / mmcv-full
# 1.x, which conflict with this project's stack — so it lives in its own venv
# and is invoked as a subprocess (see extractors/lineformer.py).
# ---------------------------------------------------------------------------
lineformer-env:
	git submodule update --init vendor/lineformer
	uv venv .venv-lineformer --python $(LF_PY)
	uv pip install -p .venv-lineformer/bin/python "setuptools<81" wheel
	uv pip install -p .venv-lineformer/bin/python -r vendor/requirements-lineformer.txt
	# mim resolves the prebuilt wheel from download.openmmlab.com; if that host
	# is unreachable, fall back to a (slow) source build without isolation so
	# mmcv's setup.py sees our pinned setuptools/torch.
	.venv-lineformer/bin/python -m mim install "mmcv-full==1.7.1" || \
		.venv-lineformer/bin/pip install "mmcv-full==1.7.1" --no-build-isolation
	uv pip install -p .venv-lineformer/bin/python -e vendor/lineformer/mmdetection
	@echo "LineFormer env ready. Next: make lineformer-weights"

# The trained checkpoint (iter_3000.pth) is distributed via the authors'
# Google Drive folder (see vendor/lineformer/README.md). gdown fetches it.
lineformer-weights:
	mkdir -p vendor/lineformer_weights
	uv pip install -p .venv-lineformer/bin/python gdown
	.venv-lineformer/bin/python -m gdown --folder \
		"https://drive.google.com/drive/folders/1K_zLZwgoUIAJtfjwfCU5Nv33k17R0O5T" \
		-O vendor/lineformer_weights --remaining-ok || \
		echo "Download failed (offline?). Place iter_3000.pth in vendor/lineformer_weights/ manually."
