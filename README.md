# LLMForge

LLMForge is a small research project about making large language models run faster. It asks a simple question: **when does speeding up one GPU operation make the whole model respond faster?**

## How it works

1. **Check the math.** Straightforward PyTorch implementations provide expected outputs for normalization and attention. Normalization rescales a model's values, and attention lets each token use information from earlier tokens.
2. **Try faster versions.** A CUDA kernel combines residual addition and RMSNorm into one GPU operation. A Triton kernel computes attention in tiles to avoid storing the full attention matrix. A separate Apache TVM experiment tests whether a compiler can combine the normalization steps automatically.
3. **Measure the impact.** A tiny transformer compares outputs with the custom operations enabled. Benchmark scripts measure individual GPU operations and compare response times for standard vLLM, vLLM with the custom normalization kernel, and SGLang.

```mermaid
flowchart TD
    Reference["PyTorch reference"] --> Check["Check that outputs match"]
    Kernels["CUDA and Triton GPU kernels"] --> Check
    Compiler["TVM compiler experiment"] --> Check
    Check --> Model["Compare tiny transformer outputs"]
    Check --> Timing["Measure individual GPU operations"]
    Kernels --> Custom["vLLM with custom normalization"]
    Custom --> Serving["Compare response times"]
    Baselines["Standard vLLM and SGLang"] --> Serving
```

The CPU tests and TVM compiler checks have passed. GPU correctness, live serving, and performance measurements still need an NVIDIA GPU. There are no published speedup results yet.

## Try it on your computer

From the repository directory, use Python 3.10 or newer. This quick start runs on a CPU and uses a tiny model with fixed random weights, so it downloads no model and prints token IDs.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python -m runtimes.pytorch_runner --device cpu --prompt "Hello" --max-new-tokens 4
```

GPU tests skip automatically on a CPU. To include the optional compiler tests, install with `python -m pip install -e '.[dev,tvm]'` and rerun pytest.

## Run the GPU experiments

Use a Linux machine with an NVIDIA GPU, CUDA-enabled PyTorch, and a compatible CUDA toolkit with `nvcc`. Install the optional Triton dependency, then check correctness before timing the kernels.

```bash
python -m pip install -e '.[dev,triton]'
python -m pytest -q
python -m runtimes.pytorch_runner --custom --dtype float16
python -m benchmarks.bench_rmsnorm --output results/rmsnorm.json
python -m benchmarks.bench_attention --causal --output results/attention.json
```

For serving measurements, install `.[serving]` and point the benchmark at a running vLLM or SGLang server. Replace `MODEL` with the model name exposed by the server.

```bash
python -m pip install -e '.[serving]'
python -m benchmarks.bench_serving --base-url http://localhost:8000/v1 --model MODEL
```

Use the same model revision, hardware, and workload when comparing servers. The [architecture notes](docs/architecture.md) describe the vLLM adapter and how to check whether it runs the custom kernel. The [benchmark methodology](docs/benchmark_methodology.md) explains what the measurements mean, and the [profiling guide](docs/profiling.md) shows how to inspect GPU execution.

## Run on Kaggle

If you do not have an NVIDIA GPU, use [notebooks/kaggle.ipynb](notebooks/kaggle.ipynb). It runs the correctness tests, both kernel benchmarks, and a comparison of standard vLLM with the custom normalization kernel.

1. In a new Kaggle notebook, choose **File > Import Notebook** and enter `https://github.com/dhyanagni2001-commits/LLMForge/blob/main/notebooks/kaggle.ipynb`.
2. Set the accelerator to **GPU T4 x2** and turn internet on. The notebook uses one of the two GPUs.
3. Run the cells in order. Setup stops if the CUDA kernel does not compile, and the serving step fails if the custom kernel never runs.
4. Download `results.zip` from the Output panel before the session ends.

The notebook has not been validated on Kaggle yet. It does not cover SGLang, and Triton bfloat16 tests skip on a T4. Its serving results use float16 with CUDA graphs disabled, so they do not predict speedups on newer GPUs.

## Where to look

- [models/](models/) contains the PyTorch reference operations and tiny transformer.
- [kernels/](kernels/) contains the CUDA and Triton implementations.
- [compiler/tvm/](compiler/tvm/) contains the compiler experiment.
- [runtimes/](runtimes/) and [benchmarks/](benchmarks/) contain the inference and measurement tools.
- [notebooks/](notebooks/) contains the Kaggle GPU notebook.
- [tests/](tests/) contains the correctness tests.

## License

A license has not been selected.
