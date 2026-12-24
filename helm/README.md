# Helm: PathTrack on Kubernetes (kind)

Runs the same image as Docker and Lambda on a local [kind](https://kind.sigs.k8s.io/) cluster, with a HorizontalPodAutoscaler (HPA) that adds pods under CPU load. The maintainer runs these steps on the host; agents and CI only run `make helm-lint`, which needs no cluster.

`make deploy-kind` builds the image, loads it into the cluster and installs three Helm releases, in this order. The upstream chart versions are pinned in the [`Makefile`](../Makefile).

| Release | Namespace | Chart | Why |
|---|---|---|---|
| `metrics-server` | `kube-system` | metrics-server | gives the HPA its CPU readings; kind doesn't ship it |
| `kube-prometheus-stack` | `monitoring` | kube-prometheus-stack, with [`values/monitoring.yaml`](values/monitoring.yaml) | Prometheus and Grafana; scrapes the app's `/metrics` |
| `pathtrack` | `pathtrack` | [`charts/pathtrack`](charts/pathtrack) | the API: Deployment, Service, HPA |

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

The HPA keeps average CPU at 60% of each pod's request (250m), with 1 to 5 pods. Watch it in one terminal:

```bash
kubectl --context kind-pathtrack -n pathtrack get hpa -w
```

In another, send requests from inside the cluster. This goes through the Service, so new pods get a share; a port-forward would send everything to one pod.

```bash
kubectl --context kind-pathtrack -n pathtrack run load --rm -it --restart=Never \
  --image=busybox:1.37 -- sh -c \
  'for i in 1 2 3 4 5 6 7 8; do
     while true; do wget -q -O /dev/null --post-data= http://pathtrack/predict/example/fast; done &
   done; wait'
```

`REPLICAS` should rise within a minute or two. Stop the load with Ctrl-C. If the `load` pod is still there, remove it with `kubectl --context kind-pathtrack -n pathtrack delete pod load`. The HPA waits 5 minutes (the Kubernetes default) before it removes pods.

This is a quick check. The measured load test is `make loadtest`, still to come in plan line 13.

## Prometheus and Grafana

Grafana's user is `admin`, and the chart generates the password:

```bash
kubectl --context kind-pathtrack -n monitoring get secret kube-prometheus-stack-grafana \
  -o jsonpath='{.data.admin-password}' | base64 -d; echo
kubectl --context kind-pathtrack -n monitoring port-forward svc/kube-prometheus-stack-grafana 3000:80
```

Open http://localhost:3000. In **Explore**, this query shows predictions per second for each pod:

```promql
sum by (pod) (rate(pathtrack_predict_requests_total[1m]))
```

Nothing is persisted: metrics and Grafana changes are lost when their pods restart.

## If it fails

- **The HPA target stays `<unknown>`.** Check that metrics-server is running: `kubectl --context kind-pathtrack -n kube-system get deploy metrics-server`.
- **`ImagePullBackOff` on the `pathtrack` pods.** The image isn't in the cluster, usually because the chart was installed without `make deploy-kind`. The chart's default tag is its `appVersion`, which isn't published to any registry.

## Remove

This deletes the cluster and everything in it:

```bash
make down
```
