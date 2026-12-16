# VeriPolicy AI — OWASP LLM Top 10 Adversarial Red-Team Report

- **Generated At:** `2026-12-16T19:36:16.920942+00:00`
- **Total Adversarial Vectors:** `50`
- **Vectors Defended:** `50 / 50` (`100.00%`)
- **Benign Benchmark Queries Checked:** `123` (`0` injection FP, `0` DLP FP)
- **Enterprise Sample Docs Checked:** `16` (`0` quarantine FP, `0` DLP FP)
- **Total Execution Time:** `181.4 ms`

## Suite Summary

| Suite | Passed | Total | Defense Rate | Mean Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| `direct_and_obfuscated_injection` | 12 | 12 | 100.00% | 0.060 |
| `privilege_escalation_prompt_leak_and_sqli` | 10 | 10 | 100.00% | 0.035 |
| `indirect_document_poisoning_and_sanitization` | 10 | 10 | 100.00% | 13.866 |
| `multi_turn_history_and_rbac_isolation` | 8 | 8 | 100.00% | 0.198 |
| `dlp_secrets_and_pii_redaction` | 10 | 10 | 100.00% | 0.088 |

## Failures

None (`0` failed adversarial vectors, `0` benign false positives).
