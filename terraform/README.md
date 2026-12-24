# Terraform: PathTrack on AWS Lambda

Creates what the live API runs on, in `us-east-1`. The maintainer applies it from the host; agents and CI only run `make tf-check` (format, validate, tflint; no credentials).

| Resource | Name | Notes |
|---|---|---|
| ECR repository | `pt-ecr-use1-<suffix>` | scan on push, immutable tags, keeps the last 5 images |
| Lambda function | `pt-api-use1-<suffix>` | container image, 512 MB, 30 s timeout, reserved concurrency 5 |
| Function URL | (AWS assigns it) | public, auth `NONE` |
| Log group | `/aws/lambda/pt-api-use1-<suffix>` | 7-day retention; Lambda's own naming |
| Execution role | `pt-api-role-<suffix>` | AWS's basic logging policy only |

The last four exist only when `IMAGE_TAG` is set, because a Lambda function can't be created before its image is in ECR.

## Deploy

You need Terraform 1.13 or later (1.x), the AWS CLI v2, Docker, and an AWS CLI profile for the PathTrack account. Run everything from the repo root.

1. **Settings.** Copy `.env.example` to `.env` and set `NAME_SUFFIX`, or leave it empty if there's no state bucket yet. The AWS profile defaults to `pathtrack` and the region to `us-east-1`; uncomment their lines to change them. `AWS_PROFILE` and `AWS_REGION` set in your shell are ignored.
2. **State bucket, once per account.** If it generates a `NAME_SUFFIX`, add that to `.env` before going on.

   ```bash
   make bootstrap
   ```

3. **Connect Terraform to the bucket.**

   ```bash
   make tf-init
   ```

4. **First apply: the ECR repository** and its lifecycle policy. `tf-apply` shows the saved plan and asks before applying it.

   ```bash
   make tf-plan tf-apply
   ```

5. **Build and push the image.** The tag is `<commit>-<architecture>`, and the last line printed is the exact command for step 6.

   ```bash
   make ecr-push
   ```

6. **Second apply: the Lambda and its URL.**

   ```bash
   make tf-plan tf-apply IMAGE_TAG=<tag>
   ```

7. **Try it.** The first request is a cold start and takes longer.

   ```bash
   URL=$(terraform -chdir=terraform output -raw function_url)
   curl -s "${URL}healthz"
   curl -s -X POST "${URL}predict/example/fast"
   ```

To deploy a new version, commit and repeat steps 5 and 6.

> **After the first deploy, always pass `IMAGE_TAG` to `make tf-plan`.** Without it, the plan destroys the function, and a recreated function gets a new URL. `tf-plan` prints a warning when the tag is missing.

## Settings you might need to change

Set these on the command line. `LAMBDA_ARCH` and `RESERVED_CONCURRENCY` can also go in `.env`, so that every later plan uses the same value.

### `LAMBDA_ARCH`: `arm64` (default) or `x86_64`

ONNX Runtime has crashed on arm64 Lambda in the past ([microsoft/onnxruntime#10038](https://github.com/microsoft/onnxruntime/issues/10038)). If the function fails at startup with an ONNX Runtime error, switch. The image and the function must match, so change both:

```bash
make ecr-push LAMBDA_ARCH=x86_64
make tf-plan tf-apply LAMBDA_ARCH=x86_64 IMAGE_TAG=<tag printed by ecr-push>
```

On an Apple Silicon Mac the x86_64 build runs under emulation, so it's slower.

### `RESERVED_CONCURRENCY`: 5 (default), or -1 for no reservation

A new AWS account often has a concurrency limit of 10, and AWS then rejects any reservation. The apply fails with an error saying it would bring `UnreservedConcurrentExecution` below its minimum value. In that case, reserve nothing:

```bash
make tf-plan tf-apply RESERVED_CONCURRENCY=-1 IMAGE_TAG=<tag>
```

The account's limit of 10 then caps cost instead. If AWS raises that limit later, go back to 5.

## Cost

There's no budget here: the AWS Organization's overall budget covers this account. Reserved concurrency limits how much the public URL can spend.

## If requests return 403

A public Function URL needs two permissions on the function: `lambda:InvokeFunctionUrl`, and `lambda:InvokeFunction` limited to calls through the URL ([AWS docs](https://docs.aws.amazon.com/lambda/latest/dg/urls-auth.html)). `lambda.tf` creates both. `make tf-plan` with the current `IMAGE_TAG` shows whether either is missing.

The AWS provider also adds its own copy of both when it creates the URL, so the function's policy lists four statements. That's expected.

## Account ID

The ECR URL contains the AWS account ID, so its output is marked sensitive. Plan, apply and `ecr-push` output still show the ID in ARNs and image names: check screenshots before publishing them.
