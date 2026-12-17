# Examples

Bundled ndt7 download-test messages for `POST /predict/example/{name}`. Each file is a valid `/predict` request body: `{"measurements": [...]}`, the messages a client received, in the ndt7 JSON shape (`TCPInfo` and `BBRInfo` blocks; µs, bytes, bytes/s). Extra keys (`description`, `ConnectionInfo`, `AppInfo`, …) are ignored.

The API loads and validates every `*.json` here at startup; the file name without `.json` is the example's name.

| Name | What it is | Real final throughput |
|---|---|---|
| `synthetic` | **Synthetic, made up** for the API skeleton (issue #8). Not an M-Lab test. A ~50 Mbps path with a 24 ms base RTT: 8 server measurements over the first 2 s, plus client `AppInfo` messages and a `ConnectionInfo` message to show they're skipped | none (it's not a real test) |

Try it (with the API running, e.g. `PATHTRACK_MODEL=tests/fixtures/stub_model.onnx make serve`):

```bash
curl -s -X POST http://localhost:8080/predict/example/synthetic
```

Real examples (fast, slow and lossy tests, from the committed M-Lab data and from real ndt7 server messages) and their true final throughput come with the rest of plan line 10. Data from those comes from *The M-Lab NDT Data Set, 2026-10-26 to 2026-11-22* (CC0).
