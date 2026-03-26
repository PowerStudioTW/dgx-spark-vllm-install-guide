# DGX Spark (GB10) vLLM 安裝指南

> 適用於：NVIDIA DGX Spark / GB10 (sm_121a, aarch64, CUDA 13)
> 測試日期：2026-03-26
> 最終環境：vLLM nightly cu130 + PyTorch 2.10.0+cu130

---

## 第一步：建立乾淨的 Python 虛擬環境

```bash
python3 -m venv /opt/vllm-env
source /opt/vllm-env/bin/activate
pip install uv --break-system-packages
```

## 第二步：安裝 PyTorch cu130

```bash
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu130 \
  --break-system-packages
```

驗證：
```bash
python -c "import torch; print(torch.__version__)"
# 應顯示：2.10.0+cu130
```

## 第三步：安裝 vLLM nightly cu130

```bash
uv pip install -U vllm \
  --extra-index-url https://wheels.vllm.ai/nightly/cu130
```

> ⚠️ uv 可能會把 torch 覆蓋成 CPU 版本，安裝完後需要重新裝回 cu130：

```bash
pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0 \
  --index-url https://download.pytorch.org/whl/cu130 \
  --force-reinstall --no-deps \
  --break-system-packages
```

## 第四步：設定環境變數

```bash
# CUDA 13 library path（讓 vLLM 找到 libcudart.so.13）
echo 'export LD_LIBRARY_PATH=/opt/vllm-env/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH' >> ~/.bashrc

# NVFP4 模型必備（強制用 Marlin kernel，繞過 FlashInfer JIT 編譯問題）
echo 'export VLLM_NVFP4_GEMM_BACKEND=marlin' >> ~/.bashrc
echo 'export VLLM_TEST_FORCE_FP8_MARLIN=1' >> ~/.bashrc
echo 'export VLLM_USE_FLASHINFER_MOE_FP4=0' >> ~/.bashrc
echo 'export VLLM_MARLIN_USE_ATOMIC_ADD=1' >> ~/.bashrc

source ~/.bashrc
```

## 第五步：驗證安裝

```bash
source /opt/vllm-env/bin/activate
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
python -c "import vllm; print(vllm.__version__)"
```

預期輸出：
```
2.10.0+cu130
True
0.18.x.devN+g......cu130  （nightly 版本號）
```

---

## 啟動模型範例

### FP8 模型

```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-Next-80B-A3B-Instruct-FP8 \
  --host 0.0.0.0 \
  --port 8000 \
  --generation-config vllm \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --max-num-batched-tokens 16384 \
  --enable-chunked-prefill \
  --enable-prefix-caching
```

### NVFP4 模型（環境變數已寫入 bashrc，自動生效）

```bash
python -m vllm.entrypoints.openai.api_server \
  --model RedHatAI/Qwen3-Next-80B-A3B-Instruct-NVFP4 \
  --host 0.0.0.0 \
  --port 8000 \
  --generation-config vllm \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192 \
  --max-num-batched-tokens 16384 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --trust-remote-code
```

### MiniMax M2.5 NVFP4（含 tool calling + reasoning）

```bash
python -m vllm.entrypoints.openai.api_server \
  --model saricles/MiniMax-M2.5-REAP-172B-A10B-NVFP4-GB10 \
  --host 0.0.0.0 \
  --port 8000 \
  --generation-config vllm \
  --gpu-memory-utilization 0.93 \
  --max-model-len 8192 \
  --max-num-batched-tokens 16384 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser minimax_m2 \
  --reasoning-parser minimax_m2_append_think
```

---

## GB10 已知限制

| 問題 | 原因 | 狀態 |
|------|------|------|
| FlashInfer JIT 編譯失敗 (`compute_121a`) | CUDA 12.8 不支援 sm_121a，需要 CUDA 12.9+ | 用 Marlin kernel 繞過 |
| NVFP4 模型自動選到 FlashInfer CUTLASS | vLLM 預設偏好 FlashInfer | 用 4 個環境變數強制 Marlin |
| PyTorch 警告 GPU capability 12.1 > max 12.0 | PyTorch 尚未正式支援 sm_121 | 可安全忽略 |
| `--attention-backend flashinfer` 不可用 | 同 FlashInfer JIT 問題 | 讓 vLLM 自動選 FLASH_ATTN |
| `--kv-cache-dtype fp8` 搭配 FlashInfer 不可用 | 需要 FlashInfer attention backend | 暫時不用 |

## 重要提醒

- **所有 NVFP4 模型**都需要那 4 個環境變數（已寫入 bashrc）
- **不要用 `pip install --force-reinstall`** 裝單一套件，會拉壞整個依賴鏈。如果只想重裝一個套件，用 `--force-reinstall --no-deps`
- **不要用標準 PyPI 的 vLLM**（`pip install vllm`），那是 CUDA 12 版本，在 GB10 上會出現 `libcudart.so.12` 找不到的問題
- **transformers 5.x** 可能需要安裝才能支援最新模型（如 Qwen3.5），但 vLLM 宣稱只支援 `<5`，實測可用
