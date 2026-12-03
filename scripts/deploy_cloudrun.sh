#!/usr/bin/env bash
# Deploy SteelSense AI to Google Cloud Run (free tier).
#
# Prereqs (one-time, interactive - run these yourself):
#   gcloud auth login
#   gcloud projects create steelsense-ai-prod        # or reuse an existing project
#   gcloud config set project steelsense-ai-prod
#   # then enable billing on the project in the Cloud console (free tier still applies)
#
# Then just: bash scripts/deploy_cloudrun.sh
set -euo pipefail

SERVICE="${SERVICE:-steelsense-ai}"
REGION="${REGION:-asia-south1}"          # Mumbai - lowest latency from India
PROJECT="$(gcloud config get-value project 2>/dev/null)"

if [[ -z "$PROJECT" || "$PROJECT" == "(unset)" ]]; then
  echo "No gcloud project set. Run: gcloud config set project <PROJECT_ID>" >&2
  exit 1
fi
echo ">> project=$PROJECT service=$SERVICE region=$REGION"

echo ">> enabling required APIs (idempotent, takes ~30s the first time)"
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com

# Notes on the flags below:
#   --memory 2Gi     both ONNX U-Nets load eagerly in DefectInspector.__init__
#                    (~700MB-1GB with onnxruntime + opencv + gradio). 1Gi risks OOM.
#   --cpu 2          ensemble + 4-view TTA is CPU bound; 2 vCPU keeps latency sane.
#   --cpu-boost      full CPU during cold start so model load + warmup() is quick.
#   STEELSENSE_DATA_DIR=/tmp/data
#                    Cloud Run's filesystem is read-only except /tmp, and
#                    storage.py opens a SQLite db under this path (config.py:14).
#                    /tmp is tmpfs, so inspection history resets on cold start.
#   no --port        the Dockerfile CMD honours $PORT, which Cloud Run sets to 8080.
echo ">> deploying (first build takes ~5-8 min, later ones ~2-3 min)"
gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --cpu-boost \
  --timeout 300 \
  --concurrency 4 \
  --min-instances 0 \
  --max-instances 2 \
  --set-env-vars STEELSENSE_DATA_DIR=/tmp/data

URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
echo
echo ">> live:     $URL"
echo ">> UI:       $URL/"
echo ">> API docs: $URL/docs"
echo ">> health:   $URL/api/health"
