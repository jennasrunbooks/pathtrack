// k6 load test: pushes the pods' CPU past the HPA's 60% target, so it adds pods.
// `make loadtest` runs it inside the kind cluster (job.yaml); steps in helm/README.md.
import http from "k6/http";
import { scenario } from "k6/execution";

// Requests per second in total, split evenly over the examples.
const RATE = 120;
const EXAMPLES = ["fast", "slow", "lossy"];

export const options = {
  scenarios: {
    predict: {
      executor: "constant-arrival-rate",
      rate: RATE,
      timeUnit: "1s",
      duration: "5m",
      // At most 60 requests in flight; k6 skips what doesn't fit
      // (`dropped_iterations`). If the first pod can't keep up alone, a longer queue
      // could delay /healthz past the readiness probe's timeout and take it out.
      preAllocatedVUs: 60,
      maxVUs: 60,
    },
  },
  // A Service picks a pod per connection, not per request. With reused connections,
  // new pods would get no traffic.
  noConnectionReuse: true,
  discardResponseBodies: true,
  // The run fails if 1% or more of requests fail. Latency is reported but has no
  // threshold: it depends on how busy the first pod gets before others start.
  thresholds: { http_req_failed: ["rate<0.01"] },
};

export default function () {
  const example = EXAMPLES[scenario.iterationInTest % EXAMPLES.length];
  // Fixed on purpose: this only ever loads the Service in its own namespace.
  http.post(`http://pathtrack/predict/example/${example}`);
}
