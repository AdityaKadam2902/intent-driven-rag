---
Title: Disaster Recovery and Business Continuity Plan
Version: 2.2
Status: Published
Is Active: Active
Category: Infrastructure
Effective Date: 2026-02-12
Owner: Cloud Reliability Engineering
Allowed Roles: manager, admin
---

# Disaster Recovery and Business Continuity Plan

This restricted runbook establishes Recovery Time Objectives (RTO), Recovery Point Objectives (RPO), and quarterly region-failover procedures.

## Service Recovery Objectives

| Tier | Scope | Recovery Time Objective (RTO) | Recovery Point Objective (RPO) | Failover Cadence |
| :--- | :--- | :--- | :--- | :--- |
| Tier-0 Core | Auth gateway, Postgres primary, Redis semantic cache | 4 hours | 15 minutes (WAL continuous archive) | Quarterly active-passive drill |
| Tier-1 Supporting | Ingestion worker queue, analytics dashboards | 24 hours | 1 hour | Semi-annual drill |

## Backup Encryption and Restore Validation

- Database snapshots must be replicated cross-region and encrypted using customer-managed KMS AES-256 keys retained for 35 calendar days.
- At least once every 90 calendar days, Cloud Reliability Engineering must restore a production snapshot into an isolated staging enclave and verify row-count integrity checksums.
