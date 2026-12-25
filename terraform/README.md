# Terraform: PathTrack on AWS Lambda

Creates what the live API runs on, in `us-east-1`. The maintainer applies it from the host; agents and CI only run `make tf-check` (format, validate, tflint; no credentials).

| Resource | Name | Notes |
|---|---|---|
| ECR repository | `pt-ecr-use1-<suffix>` | scan on push, immutable tags, keeps the last 5 images (20 with `CI_PUBLISH`) |
| Lambda function | `pt-api-use1-<suffix>` | container image, 512 MB, 30 s timeout, reserved concurrency 5 |
| Function URL | (AWS assigns it) | public, auth `NONE` |
| Log group | `/aws/lambda/pt-api-use1-<suffix>` | 7-day retention; Lambda's own naming |
| Execution role | `pt-api-role-<suffix>` | AWS's basic logging policy only |
| ACM certificate | for `CUSTOM_DOMAIN` | optional; always in `us-east-1` |
| CloudFront distribution | `pt-cdn-<suffix>` (its comment) | optional; origin is the Function URL |
| CloudFront cache policy | `pt-page-<suffix>` | optional; caches `/` for 5 minutes |
| GitHub OIDC provider | `token.actions.githubusercontent.com` | optional; lets GitHub Actions ask for AWS credentials |
| CI role | `pt-ci-publish-role-<suffix>` | optional; for `main` only, can only push to the ECR repository |

The Lambda, its URL, log group and role exist only when `IMAGE_TAG` is set, because a Lambda function can't be created before its image is in ECR. The certificate, distribution and cache policy are for the [custom domain](#custom-domain); the last two are for [publishing from CI](#publish-from-ci).

## Deploy

You need Terraform 1.13 or later (1.x), the AWS CLI v2, Docker, and an AWS CLI profile for the PathTrack account. Run everything from the repo root.

The plain `terraform output` commands below start with `AWS_PROFILE=pathtrack` because they read the state from S3, and only the `make` targets set the profile for you. If you changed the profile in `.env`, use that name.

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
   URL=$(AWS_PROFILE=pathtrack terraform -chdir=terraform output -raw function_url)
   curl -s "${URL}healthz"
   curl -s -X POST "${URL}predict/example/fast"
   ```

To deploy a new version, commit and repeat steps 5 and 6.

> **After the first deploy, always pass `IMAGE_TAG` to `make tf-plan`.** Without it, the plan destroys the function and the CloudFront distribution. A recreated function gets a new URL, and a recreated distribution a new `*.cloudfront.net` name. `tf-plan` prints a warning when the tag is missing.

## Custom domain

Optional: serves the API at `https://pathtrack.jennasrunbooks.com` through CloudFront. The Function URL keeps working, with or without it.

DNS is at Namecheap, so Terraform prints the records and you add them by hand. That takes two applies: CloudFront only accepts a certificate that's already issued, and ACM only issues it once it finds the validation record.

**In Namecheap** (Domain List → Manage → Advanced DNS), the *Host* field takes only the part before `.jennasrunbooks.com`; Namecheap adds the rest. Leave out trailing dots.

1. **Certificate.** Add this to `.env`, so that every later plan has it:

   ```bash
   CUSTOM_DOMAIN=pathtrack.jennasrunbooks.com
   ```

   Then apply and print the validation record. This step doesn't need the Lambda; if it's already deployed, pass its tag.

   ```bash
   make tf-plan tf-apply IMAGE_TAG=<tag>
   AWS_PROFILE=pathtrack terraform -chdir=terraform output certificate_validation_cname
   ```

2. **Validation record.** Add it at Namecheap:

   | Type | Host | Value |
   |---|---|---|
   | CNAME | the output's `name`, up to `.pathtrack` (`_<hash>.pathtrack`) | the output's `value` |

   Wait until the certificate shows **Issued** in the ACM console (`us-east-1`). It usually takes minutes, sometimes hours. **Keep this record for good:** ACM also uses it to renew the certificate.

3. **Distribution.** Add this to `.env`, then apply. The Lambda must be deployed, or be part of the same plan. CloudFront takes several minutes.

   ```bash
   CERTIFICATE_ISSUED=true
   ```

   ```bash
   make tf-plan tf-apply IMAGE_TAG=<tag>
   AWS_PROFILE=pathtrack terraform -chdir=terraform output cloudfront_domain
   ```

4. **Domain record.** Add it at Namecheap, and remove any other record with the host `pathtrack`:

   | Type | Host | Value |
   |---|---|---|
   | CNAME | `pathtrack` | the `cloudfront_domain` output |

5. **Try it.**

   ```bash
   curl -s https://pathtrack.jennasrunbooks.com/healthz
   curl -s -X POST https://pathtrack.jennasrunbooks.com/predict/example/fast
   ```

   If the name doesn't resolve yet, use the `*.cloudfront.net` name instead: it works without the Namecheap record.

**Caching.** Only `/` is cached, for 5 minutes, so the results page can be that far behind a deploy. Every other path goes to the Lambda each time.

**If it fails:**

- **The certificate stays "Pending validation".** Compare `dig +short CNAME <output name>` with the output's value. A doubled domain (`….jennasrunbooks.com.jennasrunbooks.com`) is the usual mistake. If the domain has CAA records, one must allow `amazon.com`.
- **"Your account must be verified before you can add new CloudFront resources".** AWS sometimes blocks new accounts. Open a support case (Account and billing), and use the Function URL until it's resolved.

To take it down, remove the `pathtrack` record at Namecheap, comment out both settings and apply with the current `IMAGE_TAG`. The Lambda and its URL don't change.

## Publish from CI

Optional: every merge to `main` that changes the image pushes it to ECR, so you can skip `make ecr-push`. Deploying is still step 6 of [Deploy](#deploy). GitHub Actions gets 30-minute credentials through OIDC, and no AWS keys are stored.

1. **IDs.** GitHub puts the owner's and repository's numeric IDs in its token, and the role's trust policy checks them. Print them:

   ```bash
   gh api repos/jennasrunbooks/pathtrack --jq '"owner \(.owner.id)  repo \(.id)"'
   ```

   Add them to `.env`, so that every later plan has them:

   ```bash
   CI_PUBLISH=true
   GITHUB_OWNER_ID=<owner>
   GITHUB_REPO_ID=<repo>
   ```

2. **Apply,** with the tag that's deployed now. The plan should say **4 to add, 0 to change, 1 to destroy**: the OIDC provider, the role, its policy, and the lifecycle policy, which is replaced to go from 5 images to 20 because the AWS provider can't update one. The lifecycle policy must be the only thing destroyed; if anything else is, don't apply. Replacing it deletes no images.

   ```bash
   make tf-plan tf-apply IMAGE_TAG=<current tag>
   ```

3. **Secrets.** These go straight from Terraform to GitHub, so the account ID is never printed:

   ```bash
   AWS_PROFILE=pathtrack terraform -chdir=terraform output -raw ci_publish_role_arn | gh secret set AWS_ECR_ROLE_ARN
   AWS_PROFILE=pathtrack terraform -chdir=terraform output -raw ci_publish_repository | gh secret set ECR_REPOSITORY
   ```

4. **Workflow.** Move `docs/proposed-workflows/publish-image.yaml` to `.github/workflows/`, without its `# PROPOSED` line, and merge. That merge doesn't change the image, so start the first run by hand:

   ```bash
   gh workflow run publish-image.yaml --ref main
   ```

5. **Deploy.** The run's summary shows the tag and the deploy command.

**Tags** are `<commit>-<architecture>`, the same as `make ecr-push`. If the tag is already in ECR, the run pushes nothing.

**Don't let the live image expire.** ECR deletes the oldest images beyond the last 20, even one that's in use, and the Lambda fails if its image is deleted. Deploy a recent image before 20 newer ones are published. Setting `CI_PUBLISH` back to `false` replaces the lifecycle policy again, with a limit of 5, and ECR then deletes the older images: deploy one of the newest 5 first.

**If you change `LAMBDA_ARCH`,** also change `ARCH` and `runs-on` in the workflow.

**If AWS refuses the role** (`Not authorized to perform sts:AssumeRoleWithWebIdentity`), check that both IDs are right and that the run was on `main`.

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
