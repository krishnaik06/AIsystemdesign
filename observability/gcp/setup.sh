#!/usr/bin/env bash
# Section 16 on Google Cloud: logs, traces and alerts for the Cloud Run service.
# Read before running: it changes your project. PROJECT and REGION are yours.
set -euo pipefail
PROJECT="${PROJECT:?set PROJECT=your-project-id}"

# 1. Traces: Cloud Trace takes OpenTelemetry spans. The service account needs to write them.
gcloud services enable cloudtrace.googleapis.com monitoring.googleapis.com \
  logging.googleapis.com --project "$PROJECT"
SA="$(gcloud run services describe documind-api --region "${REGION:-europe-west1}" \
  --project "$PROJECT" --format 'value(spec.template.spec.serviceAccountName)')"
gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$SA" \
  --role roles/cloudtrace.agent

# 2. The app: JSON logs linked to traces, spans to Cloud Trace
#    (the image needs the gcp extra: uv sync --extra gcp)
gcloud run services update documind-api --region "${REGION:-europe-west1}" --project "$PROJECT" \
  --update-env-vars "LOG_FORMAT=json,TRACING=otel,OTEL_EXPORTER=gcp,GOOGLE_CLOUD_PROJECT=$PROJECT"

# 3. Cost per answer, from the logs; and the alerts
gcloud logging metrics create documind_cost_usd --project "$PROJECT" \
  --config-from-file observability/gcp/cost-metric.yaml
gcloud monitoring policies create --project "$PROJECT" \
  --policy-from-file observability/gcp/alert-latency.yaml
gcloud monitoring policies create --project "$PROJECT" \
  --policy-from-file observability/gcp/alert-errors.yaml
echo "Alerts created. Add a notification channel (email, Slack) in Cloud Monitoring → Alerting."
