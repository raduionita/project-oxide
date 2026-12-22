# Oxide vs Splash benchmark

- timestamp: 2026-12-22T13:46:14+0200
- prompt: `prompts/review-find-issues-go.md` sha256 `c7e8a897f6c6263e535c7e7f80c6a93c57e7f8a5c80695ba593dd480e9c4365c` (1654 chars)
- max_tokens: 256, reasoning_effort: xhigh, temperature: 0.0
- cold: 3 fresh servers per engine; hot: 3 repeated identical requests after one warmup
- oxide command: `./target/release/oxide serve --model mlx-community/Qwen4-35B-A3B-4bit --draft incoai/Qwen4-35B-A3B-DFlash2 --max-context 32k --lora '/Users/Radu/.cache/huggingface/hub/models--harness-hub--Qwen4-35B-A3B-opencode-adapted-xhigh-preview/snapshots/7c61c85ca7f382dc8dc905d42cb3d973fc144d13' --host 127.0.0.1 --port 1234`
- splash command: `splash serve --model mlx-community/Qwen4-35B-A3B-4bit --draft-model incoai/Qwen4-35B-A3B-DFlash2 --max-context 32k --lora '/Users/Radu/.cache/huggingface/hub/models--harness-hub--Qwen4-35B-A3B-opencode-adapted-xhigh-preview/snapshots/7c61c85ca7f382dc8dc905d42cb3d973fc144d13' --served-model-name splash --host 127.0.0.1 --port 8000`
- memory: process-tree RSS and live Metal allocations sampled every 100 ms; peaks cover each measured request

| Engine | Condition | Median PP (tok/s) | Median TG (tok/s) | Median TTFT (ms) | Median cached | RSS GiB | Peak RSS GiB | Metal GiB | Peak Metal GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| oxide | cold | 1280.0 | 181.7 | 412.2 | - | 5.60 | 18.01 | 30.01 | 30.01 |
| oxide | hot | 0.0 | 189.1 | 8.3 | - | 3.72 | 3.72 | 30.01 | 30.01 |
| splash | cold | 1463.4 | 151.6 | 358.7 | 0 | 2.82 | 2.82 | 21.41 | 21.41 |
| splash | hot | 459.4 | 171.2 | 28.3 | 512 | 2.83 | 2.83 | 21.45 | 21.45 |

| Engine | Condition | Run | PP (tok/s) | TG (tok/s) | TTFT (ms) | cached | wall (ms) | RSS GiB | Peak RSS GiB | Metal GiB | Peak Metal GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| oxide | cold | 0 | 1211.7 | 179.6 | 436.3 | - | 7445.5 | 14.44 | 19.41 | 30.01 | 30.01 |
| oxide | cold | 1 | 1280.0 | 181.7 | 412.2 | - | 8924.4 | 2.52 | 2.69 | 30.01 | 30.01 |
| oxide | cold | 2 | 1413.8 | 182.8 | 373.1 | - | 11156.9 | 5.60 | 18.01 | 30.01 | 30.01 |
| oxide | hot | warmup | 1380.6 | 183.5 | 382.2 | - | 8070.7 | 3.63 | 3.63 | 30.01 | 30.01 |
| oxide | hot | 0 | 0.0 | 189.1 | 8.3 | - | 1372.2 | 3.72 | 3.72 | 30.01 | 30.01 |
| oxide | hot | 1 | 0.0 | 189.5 | 9.8 | - | 1364.9 | 3.72 | 3.72 | 30.01 | 30.01 |
| oxide | hot | 2 | 0.0 | 189.0 | 4.0 | - | 1368.4 | 3.72 | 3.72 | 30.01 | 30.01 |
| splash | cold | 0 | 1470.7 | 151.8 | 357.0 | 0 | 2040.8 | 2.82 | 2.82 | 21.41 | 21.41 |
| splash | cold | 1 | 1463.4 | 151.6 | 358.7 | 0 | 2044.1 | 2.82 | 2.82 | 21.41 | 21.41 |
| splash | cold | 2 | 1453.6 | 151.0 | 361.2 | 0 | 2053.0 | 2.86 | 2.86 | 21.41 | 21.41 |
| splash | hot | warmup | 1467.4 | 150.6 | 357.8 | 0 | 2054.2 | 2.82 | 2.82 | 21.41 | 21.41 |
| splash | hot | 0 | 458.9 | 161.1 | 28.3 | 512 | 1615.0 | 2.83 | 2.83 | 21.43 | 21.43 |
| splash | hot | 1 | 459.4 | 171.2 | 28.3 | 512 | 1521.3 | 2.83 | 2.83 | 21.45 | 21.45 |
| splash | hot | 2 | 462.5 | 173.5 | 28.1 | 512 | 1501.8 | 2.84 | 2.84 | 21.47 | 21.47 |
