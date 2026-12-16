---
Title: Production Incident Response SOP
Version: 1.4
Status: Published
Is Active: Active
Category: Engineering and SRE
Effective Date: 2026-02-10
Owner: Site Reliability Engineering
Allowed Roles: employee, manager, admin
---

# Production Incident Response SOP

This runbook standardizes severity classification, response SLAs, escalation paths, and post-incident reviews across production services.

## Severity Tiers and Response SLAs

| Severity Level | Customer Impact | Initial Ack SLA | Update Cadence | Incident Commander Required | Post-Mortem Deadline |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SEV-1 (Critical) | Full outage or data security breach | 15 minutes | Every 30 minutes | Yes (SRE Lead or VP Eng) | Within 48 hours of resolution |
| SEV-2 (High) | Major feature degraded (>20% traffic) | 30 minutes | Every 2 hours | Yes (On-Call Lead) | Within 5 business days |
| SEV-3 (Medium) | Minor partial bug with workaround | 4 business hours | Daily in Slack | No (Owning Squad Lead) | Optional |

## Communication and Escalation Channels

- Declared SEV-1 and SEV-2 incidents must open a dedicated `#inc-<id>` Slack bridge channel AND page the primary PagerDuty rotation.
- External customer status page updates for SEV-1 outages require sign-off from BOTH the Incident Commander AND Customer Support Lead before publication.

## Blameless Post-Mortem Requirements

- Every SEV-1 post-mortem must document exact root cause, timeline timestamps in UTC, detection gap, and tracked Jira remediation owners before ticket closure.
- Remediation action items tagged `sev1-preventive` cannot be deprioritized below P1 in sprint planning without VP Engineering waiver.
