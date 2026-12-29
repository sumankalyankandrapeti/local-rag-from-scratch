# Structured Extraction & Guardrails API Notes

## Forced JSON via Tool Schemas
Asking an LLM to "please return JSON" occasionally produces markdown fences or missing fields. Instead, define a Pydantic v2 schema (`SupportTicketExtraction`), export `model_json_schema()`, and force Amazon Bedrock Converse API to invoke that tool via `toolChoice`. Validate every response with `model_validate()` and retry up to `max_attempts = 2`.

## Safety Gate and Prompt-Injection Defense
Before calling Bedrock, the FastAPI endpoint screens user text against known prompt-injection patterns such as "ignore previous instructions" or "reveal your system prompt". Any suspected attack is rejected immediately with HTTP 400 so zero inference tokens are spent.

## PII Redaction Rules
Sensitive identifiers are masked locally before leaving the application: email addresses become `[REDACTED_EMAIL]`, phone numbers become `[REDACTED_PHONE]`, and 13-to-16 digit card-like sequences become `[REDACTED_CARD]`. The API returns `pii_masked_fields` in the response for auditability.

## Managed Bedrock Guardrails Plug-In
Setting the environment variable `BEDROCK_GUARDRAIL_ID` activates Amazon Bedrock Guardrails alongside local checks (`guardrail_mode: "local+bedrock-guardrail"`). If omitted, the service runs in `local-only` mode so learners can test safely without extra AWS setup.

## Error Codes and Status Mapping
- HTTP 200: Valid extracted JSON returned with token counts and estimated USD cost.
- HTTP 400: Request blocked by safety gate (suspected prompt injection).
- HTTP 422: Request body failed FastAPI input validation (text shorter than 10 characters).
- HTTP 502: Upstream Bedrock call or schema retry loop failed.