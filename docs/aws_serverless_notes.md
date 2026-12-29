# AWS Serverless Reference Notes

## Core Request Flow
A typical beginner serverless backend routes browser requests through Amazon API Gateway (HTTP API) to an AWS Lambda function (Python 3.12), which reads and writes records in Amazon DynamoDB (On-Demand). Execution logs and errors are automatically captured by Amazon CloudWatch Logs.

## Atomic Click Counters
In the URL Shortener project, each redirect triggers `UpdateExpression: "SET clicks = if_not_exists(clicks, :zero) + :inc"` with `ConditionExpression: "attribute_exists(shortCode)"`. Atomic updates prevent concurrent requests from overwriting each other's counts.

## Async RAG Ingestion with SQS and DLQ
For large PDFs, decouple upload from query processing: S3 ObjectCreated events send messages to an SQS queue (`rag-ingest-queue`, visibility timeout 180 seconds) backed by a Dead Letter Queue (`rag-ingest-dlq`) with `maxReceiveCount = 3`. Failed files stop retrying after 3 attempts instead of burning embedding tokens forever.

## Multi-Tenant Isolation
Store tenant uploads under the S3 prefix `docs/{tenant_id}/{filename}`. Always apply the `tenant_id` filter BEFORE vector similarity scoring—never filter unauthorized chunks after generation.

## Budget Guardrails
AWS Lambda, DynamoDB On-Demand, and API Gateway HTTP API scale to zero when idle. Set up a $5 monthly AWS Budget alert on day one, and note that Amazon OpenSearch Serverless has an OCU baseline cost rather than scaling to zero.