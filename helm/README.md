# Helm: PathTrack on Kubernetes (kind)

Runs the same image as Docker and Lambda on a local [kind](https://kind.sigs.k8s.io/) cluster, with a HorizontalPodAutoscaler (HPA) that adds pods under CPU load. The maintainer runs these steps on the host; agents and CI only run `make helm-lint`, which needs no cluster.

`make deploy-kind` builds the image, loads it into the cluster and installs three Helm releases, in this order. The upstream chart versions are pinned in the [`Makefile`](../Makefile).

| Release | Namespace | Chart | Why |
|---|---|---|---|
| `metrics-server` | `kube-system` | metrics-server | gives the HPA its CPU readings; kind doesn't ship it |
| `kube-prometheus-stack` | `monitoring` | kube-prometheus-stack, with [`values/monitoring.yaml`](values/monitoring.yaml) | Prometheus and Grafana; scrapes the app's `/metrics` |
| `pathtrack` | `pathtrack` | [`charts/pathtrack`](charts/pathtrack) | the API: Deployment, Service, HPA, and its Grafana dashboard |

## Deploy

You need Docker (running), kind, kubectl and Helm. Run everything from the repo root.

1. **Create the cluster and install everything.** The first run downloads the monitoring images, so it takes several minutes.

   ```bash
   make kind-up deploy-kind
   ```

   After a code change, run `make deploy-kind` again. The image tag is the image's own ID, so the pods are replaced only if the image changed.

2. **Check it.** The HPA's target should read like `cpu: 2%/60%`. `<unknown>` is normal for the first minute or so, until metrics-server has readings.

   ```bash
   kubectl --context kind-pathtrack -n pathtrack get deploy,svc,hpa,pods
   ```

3. **Call the API.** The Service is only reachable inside the cluster, so forward a port and leave this running:

   ```bash
   kubectl --context kind-pathtrack -n pathtrack port-forward svc/pathtrack 8080:80
   ```

   Then, in another terminal:

   ```bash
   curl -s localhost:8080/healthz
   curl -s -X POST localhost:8080/predict/example/fast
   ```

## See the HPA scale

The HPA keeps average CPU at 60% of each pod's request (250m), with 1 to 5 pods. Start the load test:

```bash
make loadtest
```

It starts a Kubernetes Job, [`loadtest/job.yaml`](../loadtest/job.yaml), that runs [k6](https://grafana.com/docs/k6/latest/) inside the cluster for 5 minutes: 120 requests/s in total, split evenly over the `fast`, `slow` and `lossy` examples. To change the rate, edit `RATE` in [`loadtest/loadtest.js`](../loadtest/loadtest.js). Running it again replaces the last run.

Watch the HPA. `REPLICAS` should rise above 1 within a minute or two:

```bash
kubectl --context kind-pathtrack -n pathtrack get hpa -w
```

After the load stops, the HPA waits 5 minutes (the Kubernetes default) before it removes pods. To stop early: `kubectl --context kind-pathtrack -n pathtrack delete job loadtest`.

## Prometheus and Grafana

Grafana's user is `admin`, and the chart generates the password:

```bash
kubectl --context kind-pathtrack -n monitoring get secret kube-prometheus-stack-grafana \
  -o jsonpath='{.data.admin-password}' | base64 -d; echo
kubectl --context kind-pathtrack -n monitoring port-forward svc/kube-prometheus-stack-grafana 3000:80
```

Open http://localhost:3000/d/pathtrack. The **PathTrack** dashboard shows requests per second, p50 and p95 inference latency, a histogram of the predicted Mbps, and the pod count. It comes from [`dashboards/pathtrack.json`](charts/pathtrack/dashboards/pathtrack.json) in the chart: to change it, edit that file and run `make deploy-kind`.

Nothing is persisted: metrics and Grafana changes are lost when their pods restart.

## Save the evidence

These go in `docs/images/`. Have the HPA watch and the dashboard open before you run `make loadtest`.

| File | What | When |
|---|---|---|
| `hpa-scale-out.png` | the terminal with `kubectl get hpa -w` | once `REPLICAS` is above 1 |
| `grafana-pathtrack.png` | the PathTrack dashboard, last 15 minutes | near the end of the 5 minutes, while requests are still coming in |
| `loadtest-output.txt` | k6's summary | with the first command below |

```bash
kubectl --context kind-pathtrack -n pathtrack logs -f job/loadtest > docs/images/loadtest-output.txt
kubectl --context kind-pathtrack -n pathtrack get job loadtest
```

The first command waits until k6 exits, whether the run passed or failed. If it says the container is waiting to start, the k6 image is still downloading: try again in a few seconds. The second shows the result:

- **`Complete`:** fewer than 1% of requests failed.
- **`Failed`:** 1% or more failed, or k6 couldn't run. The end of the output file says which.

In the summary, `http_req_duration` has the p95 latency. It has no pass mark, because the first pod is meant to be overloaded. `dropped_iterations` counts requests k6 skipped because 60 were already in flight; expect some until the new pods are ready.

## If it fails

- **The HPA target stays `<unknown>`.** Check that metrics-server is running: `kubectl --context kind-pathtrack -n kube-system get deploy metrics-server`.
- **`ImagePullBackOff` on the `pathtrack` pods.** The image isn't in the cluster, usually because the chart was installed without `make deploy-kind`. The chart's default tag is its `appVersion`, which isn't published to any registry.
- **The PathTrack dashboard isn't in Grafana.** Check that its ConfigMap exists: `kubectl --context kind-pathtrack -n pathtrack get configmap pathtrack-dashboard`. Grafana can take a minute to load it.
- **The load test doesn't start or fails.** `kubectl --context kind-pathtrack -n pathtrack describe job loadtest` and `kubectl --context kind-pathtrack -n pathtrack get pods` show why.

## Remove

This deletes the cluster and everything in it:

```bash
make down
```
