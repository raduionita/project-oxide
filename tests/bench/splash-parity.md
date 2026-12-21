# Oxide vs Splash benchmark

- timestamp: 2026-12-21T18:03:17+0200
- prompt: `prompts/review-find-issues-go.md` sha256 `c7e8a897f6c6263e535c7e7f80c6a93c57e7f8a5c80695ba593dd480e9c4365c` (1654 chars)
- max_tokens: 256, reasoning_effort: xhigh, temperature: 0.0
- cold: 3 fresh servers per engine; hot: 3 repeated identical requests after one warmup
- oxide command: `cargo run --release -p oxide -- serve --model mlx-community/Qwen4-35B-A3B-4bit --draft incoai/Qwen4-35B-A3B-DFlash2 --lora '/Users/Radu/.cache/huggingface/hub/models--harness-hub--Qwen4-35B-A3B-opencode-adapted-xhigh-preview/snapshots/7c61c85ca7f382dc8dc905d42cb3d973fc144d13' --host 127.0.0.1 --port 1234`
- splash command: `splash serve --model unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --draft-model incoai/Qwen4-35B-A3B-DFlash2 --lora '/Users/Radu/.cache/huggingface/hub/models--harness-hub--Qwen4-35B-A3B-opencode-adapted-xhigh-preview/snapshots/7c61c85ca7f382dc8dc905d42cb3d973fc144d13' --served-model-name splash --host 127.0.0.1 --port 8000`

| Engine | Condition | Median PP (tok/s) | Median TG (tok/s) | Median TTFT (ms) | Median cached |
|---|---|---:|---:|---:|---:|
| oxide | cold | 826.0 | 107.0 | 639.4 | - |
| oxide | hot | 0.0 | 134.3 | 9.2 | - |
| splash | cold | 1357.3 | 131.5 | 386.8 | 0 |
| splash | hot | 417.5 | 159.1 | 31.1 | 512 |

| Engine | Condition | Run | PP (tok/s) | TG (tok/s) | TTFT (ms) | cached | wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| oxide | cold | 0 | 708.0 | 107.0 | 743.3 | - | 9519.6 |
| oxide | cold | 1 | 1083.4 | 108.5 | 486.4 | - | 12933.9 |
| oxide | cold | 2 | 826.0 | 105.3 | 639.4 | - | 10332.1 |
| oxide | hot | warmup | 1016.1 | 114.8 | 519.1 | - | 12897.9 |
| oxide | hot | 0 | 0.0 | 126.4 | 8.4 | - | 2044.6 |
| oxide | hot | 1 | 0.0 | 136.9 | 22.1 | - | 1898.8 |
| oxide | hot | 2 | 0.0 | 134.3 | 9.2 | - | 1924.6 |
| splash | cold | 0 | 1385.3 | 131.9 | 379.0 | 0 | 2324.6 |
| splash | cold | 1 | 1355.1 | 128.6 | 387.4 | 0 | 2387.7 |
| splash | cold | 2 | 1357.3 | 131.5 | 386.8 | 0 | 2334.8 |
| splash | hot | warmup | 1432.4 | 126.8 | 366.5 | 0 | 2382.7 |
| splash | hot | 0 | 417.5 | 164.4 | 31.1 | 512 | 1593.5 |
| splash | hot | 1 | 403.4 | 159.1 | 32.2 | 512 | 1645.6 |
| splash | hot | 2 | 420.5 | 156.4 | 30.9 | 512 | 1671.2 |
