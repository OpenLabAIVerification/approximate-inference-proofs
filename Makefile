# `make check` runs every check CI runs, in the same order. Install docs/BUILD.md section 2 first.
.PHONY: check check-py check-rust docs smoke

check: check-py check-rust

check-py:
	uvx ruff@0.17.8 check circuit tools website/scripts

# Skipped: tests of `model` and `spain` that read exports made by the original Spain pipeline, which
# are not in the repository; `test_mul`, which compares random products with f32 under an absolute
# tolerance and fails at random; `eval-utils`, whose tests are timing runs.
check-rust:
	cargo clippy --release --locked --workspace --lib --bins
	cargo test --release --locked -p gf128 -p ntt -p merkle -p transcript -p bitz -p ni \
	  -p ff -p stream -p parse -p iop -p dark
	cargo test --release --locked -p model -- --skip test_gpt_ --skip test_mul
	cargo test --release --locked -p spain -- --skip stateful_simulate_layernorm --skip stateful_simulate_softmax

# The end-to-end proof of docs/BUILD.md section 5. Everything it writes is under target/.
GPT2 := https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e
SMOKE_DIR ?= target/smoke

target/venv: requirements.txt
	uv venv --clear --python 3.11 $@
	uv pip install --python $@/bin/python --require-hashes -r requirements.txt

target/gpt2:
	mkdir -p $@.part
	cd $@.part && for f in config.json generation_config.json merges.txt model.safetensors \
	  tokenizer.json tokenizer_config.json vocab.json; do curl -fL -O "$(GPT2)/$$f" || exit 1; done
	mv $@.part $@

smoke: target/venv target/gpt2
	cargo build --release --locked -p ni -p bitz
	PYTHON=target/venv/bin/python tools/smoke.sh target/gpt2 $(SMOKE_DIR)

# Needs Node 24 and pnpm.
docs:
	cd website && pnpm install --frozen-lockfile && pnpm test && pnpm figures && pnpm build
