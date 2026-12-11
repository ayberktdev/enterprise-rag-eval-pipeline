# Incident Runbook: Gateway Error Codes

## ERR-4092: Rate Limit Quota Exhausted
Error `ERR-4092` occurs when an API client exceeds its token bucket quota in Redis. The gateway immediately rejects the request with HTTP 429 Too Many Requests and emits a `Retry-After` header measured in seconds. On-call engineers should inspect the `tenant_id` dimension in Grafana before adjusting subscription tier limits.

## ERR-5001: Upstream Circuit Breaker Open
Error `ERR-5001` indicates that the API Gateway tripped the circuit breaker for a downstream microservice after 5 consecutive 5xx responses within a 30-second sliding window. The gateway returns HTTP 503 Service Unavailable and enters a half-open state after 60 seconds.

## ERR-3018: Qdrant Collection Schema Mismatch
Error `ERR-3018` is logged during ingestion when a point payload or vector dimension does not match the target Qdrant collection configuration. Operators must verify `EMBEDDING_DIM` and named vector keys (`dense` and `sparse`) before re-indexing.

## ERR-1044: JWT Signature Verification Failed
Error `ERR-1044` is raised when an incoming bearer token fails RS256 public key validation or uses a revoked key ID (`kid`). Clients must refresh their token from the identity service within 15 seconds.
