---
Title: Data Privacy and GDPR Compliance Policy
Version: 3.0
Status: Published
Is Active: Active
Category: Legal and Privacy
Effective Date: 2026-02-15
Owner: Data Protection Officer (DPO)
Allowed Roles: employee, manager, admin
---

# Data Privacy and GDPR Compliance Policy

This policy establishes mandatory data handling, subject rights fulfillment, and breach reporting controls under GDPR and CCPA.

## Data Classification Tiers

| Classification Tier | Examples | Storage Encryption | External AI Prompting Allowed |
| :--- | :--- | :--- | :--- |
| Public | Marketing blog posts, press releases | Optional in transit | Yes |
| Internal | General SOPs, sprint architecture notes | TLS in transit + AES-256 at rest | Enterprise zero-retention endpoints only |
| Confidential | Customer usage telemetry, financials | AES-256 + strict RBAC | Only with DPO approval |
| Restricted PII | SSNs, passport scans, medical records | AES-256 KMS CMK + field masking | Strictly prohibited |

## Data Subject Access Requests (DSAR)

- Verified customer access, export, or right-to-erasure requests must be acknowledged within 3 business days and fulfilled in full within 30 calendar days.
- Production Restricted PII must NEVER be seeded into local developer laptops or unmasked staging databases.

## Regulatory Breach Notification

- Confirmed unauthorized exfiltration of personal data must be escalated to the Data Protection Officer within 4 hours so supervisory authorities can be notified within the statutory 72-hour window.
