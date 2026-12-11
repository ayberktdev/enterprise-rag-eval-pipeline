# Security and Authentication Policy

## Token Lifecycle and Rotation
All external API access requires short-lived OAuth2 JWT bearer tokens signed with RS256. Access tokens expire after 15 minutes, while refresh tokens expire after 24 hours and must be rotated on every use. Static API keys are permitted only for internal service-to-service health probes and must be rotated every 90 days.

## Transport and Service Mesh Security
Internal communication between the API Gateway, RAG service, and Qdrant cluster must enforce mutual TLS (mTLS) in staging and production environments. Plaintext HTTP is restricted to local development containers bound to `127.0.0.1`.

## Role-Based Access Control and Audit Logging
Document ingestion (`POST /ingest`) requires the `rag:admin` role, whereas query endpoints (`POST /query`) require `rag:reader`. Every query, guardrail block, and ingestion event is written to an immutable audit log retained for 365 days.
