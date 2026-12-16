# FlashMla TTK accuracy tests

On the NPU client, set up CANN and compatible versions of Python, PyTorch, and
torch_npu. Install the operator package that matches the ops-transformer code
under test. Verify that `python -c 'import cann_ops_transformer'` and
`python -m ttk e2e --help` both work. Use the same TTK version on the client
and the worker.

The tests were verified with ops-test-kit commit
`001e22911f5d6057563cf8df123f7428737279ce`. Three-way comparison relies on its
E2E golden plugin's Promote support. The NPU test environment used Ascend950DT,
CANN 9.3.0, Python 3.10, PyTorch 2.7.1, and torch_npu 2.7.1.post11. The GPU
worker also requires CUDA, an SM90a device, and the following DeepSeek FlashMLA
revision.

```bash
git clone --recurse-submodules https://github.com/deepseek-ai/FlashMLA.git
git -C FlashMLA checkout ba89a3466e9470ad08ab39738d4e7bb66989e1e7
git -C FlashMLA submodule update --init --recursive
python -m pip install --no-build-isolation ./FlashMLA
```

The GPU reference calls `get_mla_metadata()` and the dense decode path of
`flash_mla_with_kvcache` for FP16 and BF16. It accepts BSND, BNSD, and TND
queries and restores the output to the input layout or to NTD for TND queries.
PA_BBND, PA_BNBD, and PA_NZ KV caches are repaged into 64-token blocks while
preserving the actual sequence lengths and valid tokens. The GPU path supports
unmasked attention (mode 0) and right-aligned causal attention (mode 3). The
adapter maps the equivalent mode 4 windows `(-1,-1)` and `(-1,0)` to those
two operations. Other window settings and nonempty sinks are outside the GPU
comparison scope. The adapter only rearranges native GPU outputs and excludes
LSE from comparison when it is disabled.

The mode 4 parameters `(win_left, win_right)` specify bounds relative to each
row's right-aligned position. A window of `(-1,-1)` leaves both sides
unbounded and is equivalent to mode 0. A window of `(-1,0)` leaves the left
side unbounded and ends at the aligned position, making it equivalent to
mode 3. Both cases still require the standard mode 4 compressed mask.

The GPU path supports packed TND inputs with variable sequence lengths. When
`seqused_q` is provided, each value must match the corresponding difference
between adjacent entries in `cu_seqlens_q` for TND. For BSND and BNSD, each
value must equal the S dimension of Q. The GPU interface returns no results
for unused physical query rows, so use a CPU worker for cases with those rows.

## Run the tests

Run these commands from the ops-transformer root. The first 16 smoke cases
cover FP16 and BF16, variable-length TND queries with NTD output, PA_BBND and
PA_NZ caches, modes 0 and 3, and both LSE settings. The final four cases add
per-head sinks for two-way comparison and three-way comparison with a CPU
worker. The coverage suite adds regression cases, including strided inputs.
The metadata_viewshape suite checks parameter behavior. The `gen_cases.py`
script generates all three CSV files.

```bash
assets=attention/flash_mla/tests/assets
cases="$assets/testcase/flash_mla_e2e_smoke.csv"
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare close -o flash_mla_close.csv
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare close --eager=false --aclgraph -o flash_mla_aclgraph.csv
```

Two-way comparison checks the NPU output against the mixed-precision CPU
golden. The `close` comparator uses the attention and LSE tolerances from the
CSV. After host-to-device transfer, `npu_preprocess` in `inputs.py` generates
the dynamic metadata. Both eager mode and the standard TTK ACLGraph path fill
the named dynamic slot before execution. When LSE is disabled, TTK compares
only attention. Keep the complete `spec.py` and `impl/` directory structure
on both the client and the worker. The third-party entry point is in
`impl/third_party.py`.

TTK's native L2 comparator measures the errors of the NPU and worker outputs
against the same FP32 CPU golden. With `--compare cross_check`, TTK promotes
the golden's floating-point inputs. A CPU worker runs the original
mixed-precision golden, so three-way comparison can run on an NPU host
without a GPU. Run one of the following commands on the worker. Use
`127.0.0.1` for local testing and press Ctrl+C to stop the server.

```bash
# CPU
python -m ttk.remote.server.xpu_server --devices cpu --port 9090
# GPU: for remote testing, use a worker address reachable from the client
WORKER_BIND=127.0.0.1
python -m ttk.remote.server.xpu_server --devices 0 --bind "$WORKER_BIND" --port 9090
```

Set `host` in `ttk-worker.yaml` to the selected worker and set `hardware`
to `cpu` or `gpu`.

```yaml
remote:
  endpoints:
    - host: 127.0.0.1
      port: 9090
      providers: [torch]
      hardware: cpu
```

```bash
# CPU worker: run all smoke cases
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare cross_check --config ttk-worker.yaml \
  --provider torch -o flash_mla_cpu_cross_check.csv
# GPU worker: run the 16 cases without sinks
python -m ttk e2e -i "$cases" --plugin "$assets" --backend npu --seed 42 \
  --compare cross_check --config ttk-worker.yaml \
  --provider torch --ti=0-15 -o flash_mla_gpu_cross_check.csv
```
