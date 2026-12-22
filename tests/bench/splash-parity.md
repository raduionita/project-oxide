# Oxide vs Splash benchmark

- timestamp: 2026-12-22T09:02:59+0200
- prompt: `prompts/review-find-issues-go.md` sha256 `c7e8a897f6c6263e535c7e7f80c6a93c57e7f8a5c80695ba593dd480e9c4365c` (1654 chars)
- max_tokens: 256, reasoning_effort: xhigh, temperature: 0.0
- cold: 3 fresh servers per engine; hot: 3 repeated identical requests after one warmup
- oxide command: `./target/release/oxide serve --model mlx-community/Qwen4-35B-A3B-4bit --draft incoai/Qwen4-35B-A3B-DFlash2 --lora '/Users/Radu/.cache/huggingface/hub/models--harness-hub--Qwen4-35B-A3B-opencode-adapted-xhigh-preview/snapshots/7c61c85ca7f382dc8dc905d42cb3d973fc144d13' --host 127.0.0.1 --port 1234`
- splash command: `splash serve --model mlx-community/Qwen4-35B-A3B-4bit --draft-model incoai/Qwen4-35B-A3B-DFlash2 --lora '/Users/Radu/.cache/huggingface/hub/models--harness-hub--Qwen4-35B-A3B-opencode-adapted-xhigh-preview/snapshots/7c61c85ca7f382dc8dc905d42cb3d973fc144d13' --served-model-name splash --host 127.0.0.1 --port 8000`

| Engine | Condition | Median PP (tok/s) | Median TG (tok/s) | Median TTFT (ms) | Median cached |
|---|---|---:|---:|---:|---:|
| oxide | cold | 1412.9 | 180.4 | 373.7 | - |
| oxide | hot | 0.0 | 188.1 | 5.4 | - |
| splash | cold | 1332.5 | 108.2 | 394.0 | 0 |
| splash | hot | 185.1 | 59.5 | 70.2 | 512 |

| Engine | Condition | Run | PP (tok/s) | TG (tok/s) | TTFT (ms) | cached | wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| oxide | cold | 0 | 1415.9 | 181.2 | 372.6 | - | 11626.5 |
| oxide | cold | 1 | 1412.9 | 180.4 | 373.9 | - | 11779.3 |
| oxide | cold | 2 | 1412.5 | 180.0 | 373.7 | - | 11938.1 |
| oxide | hot | warmup | 1404.4 | 176.7 | 375.9 | - | 8185.2 |
| oxide | hot | 0 | 0.0 | 188.1 | 7.4 | - | 1377.8 |
| oxide | hot | 1 | 0.0 | 187.9 | 5.4 | - | 1373.7 |
| oxide | hot | 2 | 0.0 | 188.6 | 4.8 | - | 1369.8 |
| splash | cold | 0 | 1332.5 | 129.3 | 394.0 | 0 | 2374.1 |
| splash | cold | 1 | 1392.4 | 108.2 | 377.1 | 0 | 2741.3 |
| splash | cold | 2 | 1242.5 | 66.6 | 422.5 | 0 | 4256.0 |
| splash | hot | warmup | 493.8 | 62.9 | 1063.1 | 0 | 5124.3 |
| splash | hot | 0 | 185.1 | 61.2 | 70.2 | 512 | 4241.1 |
| splash | hot | 1 | 186.7 | 56.6 | 69.6 | 512 | 4580.2 |
| splash | hot | 2 | 183.9 | 59.5 | 70.7 | 512 | 4359.6 |
