---
Title: Code Review and Production Release SOP
Version: 1.3
Status: Published
Is Active: Active
Category: Engineering
Effective Date: 2026-02-05
Owner: Platform Engineering
Allowed Roles: employee, manager, admin
---

# Code Review and Production Release SOP

This engineering standard governs pull request approvals, automated checks, deployment windows, and rollback thresholds.

## Pull Request Merge Gates

- Documentation-only or typo changes require 1 peer approval and green lint checks before merging to `main`.
- Application runtime changes require 2 independent code approvals AND all CI unit, integration, and security scan workflows passing.
- Modifications inside authentication (`app/auth/`), ACL filtering, or semantic caching directories additionally require explicit CODEOWNERS sign-off from a Staff Engineer.

## Production Deployment Windows and Freeze Rules

- Standard production deployments are permitted Monday through Thursday, 08:00 to 18:00 UTC, and Friday until 14:00 UTC.
- Routine production deployments are frozen after 14:00 UTC on Fridays and on public company holidays unless executing an approved SEV-1 emergency hotfix.
- Canary deployments must bake at 10% traffic for at least 20 minutes with zero 5xx error spike before progressive rollout to 100%.

## Automated Rollback Triggers

- Any canary release exceeding a 1.0% HTTP 5xx error rate or p95 latency regression above 2x baseline over 5 minutes must trigger immediate rollback.
