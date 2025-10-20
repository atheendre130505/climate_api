# AWS ECS Deployment Guide

## Prerequisites
- AWS account and IAM user with ECR/ECS permissions
- AWS CLI configured locally
- An ECR repository named `carbon-emissions-api`

## Steps
1. Create ECR repository (once):
   ```bash
   aws ecr create-repository --repository-name carbon-emissions-api --image-scanning-configuration scanOnPush=true --region us-east-1
   ```
2. Build and push locally (optional if not using GitHub Actions):
   ```bash
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
   docker build -t carbon-emissions-api .
   docker tag carbon-emissions-api:latest <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/carbon-emissions-api:latest
   docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/carbon-emissions-api:latest
   ```
3. Create ECS cluster and task definition:
   - Use Fargate with 0.25 vCPU / 512MB (or higher)
   - Container port 8000
   - Health check path `/health`
   - Env vars: `LOG_LEVEL`, `MLFLOW_TRACKING_URI`, optional `API_KEY`, `RATE_LIMIT`
4. Create an ALB and ECS service:
   - Target group health check: `/health`
   - Listener on port 80 (or 443 via ACM certificate)
   - Desired count ≥ 1
5. Configure GitHub Secrets for Actions:
   - `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
6. Push to `main` to trigger deployment.

## Rollbacks
- Keep previous task definition revisions; update service to an older revision if needed.

## Monitoring
- Enable AWS CloudWatch logs for the task
- Consider setting up alarms for 5xx and high latency
