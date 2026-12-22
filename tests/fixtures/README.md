# Test fixtures

| File | What it is |
|---|---|
| `ndt7-spec-example.json` | The "Measurement message" example from M-Lab's ndt7 protocol spec, v0.11.0: [`spec/ndt7-protocol.md`](https://github.com/m-lab/ndt-server/blob/1b0cc910109e0c111991b7770be77a90ae6497c7/spec/ndt7-protocol.md#measurement-message) in `m-lab/ndt-server`, Apache-2.0. Field names and values are as published. The published block isn't valid JSON, so two commas changed: one removed after `NumBytes`, one added after `UUID` |
| `synthetic.json` | A made-up `/predict` body for API tests: 8 server measurements over 2 s, plus messages the API skips. Not an M-Lab test |
| `stub_model.onnx` | A model that always predicts 42 Mbps, built by `make_stub_model.py` |
| `mini/` | A few real M-Lab tests with edge cases (CC0), built by `build_mini.py` |
| `bq_day.json`, `bq_dry_run.json` | Sample `bq` output for the extract tests |
