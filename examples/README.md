# Examples

Three real M-Lab speed tests for `POST /predict/example/{name}`. The model never trained on them: they come from the test week (Nov 16–22, 2026).

| Name | What it shows | Real final throughput | M-Lab test id |
|---|---|---|---|
| `fast` | A fast connection in Brazil, no retransmissions. Ended at M-Lab's 250 MB early exit after 4.8 s | **422.8 Mbps** | `ndt-v67j7_1794099470_0000000000116A15` |
| `slow` | A slow connection in the Philippines, no retransmissions. Ran 9.1 s | **7.7 Mbps** | `ndt-qsct2_1794094428_000000000015BC62` |
| `lossy` | A lossy path in Guadeloupe: by 3 s the server had retransmitted 17.8% as many bytes as were acknowledged. Ran 10.0 s | **28.5 Mbps** | `ndt-rdsfr_1794058211_0000000000104645` |

Try one (with `make serve` running), and compare `predicted_mbps` with the table:

```bash
curl -s -X POST http://localhost:8080/predict/example/fast
```

**What to expect.** Each file holds the test's measurements from its first 3 s. The last one comes just before 3 s, so the API predicts at T = 2 s (`"T_s": 2.0`) and ignores the later ones. `expected_error` is the model's median error at that T: half of all tests do better, half do worse.

**Stop or continue.** `confidence` is the estimated probability that the prediction is within ±15% of the final speed, and `decision` is `stop` from 0.49 up:

- `fast`: predicted 404.5 Mbps, confidence 0.90 → `stop`
- `slow`: predicted 6.6 Mbps, confidence 0.29 → `continue`
- `lossy`: predicted 31.9 Mbps, confidence 0.41 → `continue`

For `stop`, `bytes_saved_est` is a rough, low-side estimate of the bytes the rest of the test would have sent (113 MB for `fast`). For `continue` it's `null`.

**How they were picked.** By a fixed rule that never looks at a prediction: the test-week tests closest to the 90th and 10th percentile of final throughput, and a typical one among the 10% with the most retransmission. [`scripts/build_examples.py`](../scripts/build_examples.py) has the exact rule and rebuilds the files.

## Format

Each file is a valid `/predict` request body, so `-d @examples/fast.json` works too:

- **`measurements`**: the server's ndt7 messages, with `TCPInfo` and `BBRInfo` blocks (µs, bytes, bytes/s).
- **`country`** (optional): the client's two-letter country code. The model uses it, but ndt7 messages don't carry it. Without it the model uses "other".
- `description` and `test_id` are for readers; the API ignores them.

**The API needs the full `TCP_INFO` an M-Lab ndt7 server sends.** The example message in [M-Lab's ndt7 spec](https://github.com/m-lab/ndt-server/blob/main/spec/ndt7-protocol.md#measurement-message) shows a smaller set. Beyond it, the API also requires `SndCwnd`, `TotalRetrans`, `CAState` and `DeliveryRate`; a 422 names any that are missing. `BBRInfo` is optional and counts as 0 when absent.

This is tested against the spec's documented message shape and archived M-Lab measurements, not a live ndt7 client.

Data: *The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22* (CC0). See [data/ATTRIBUTION.md](../data/ATTRIBUTION.md).
