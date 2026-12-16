---
Title: Enterprise Generative AI Acceptable Use Policy
Version: 1.8
Status: Published
Is Active: Active
Category: Security and Engineering
Effective Date: 2026-02-18
Owner: AI Governance Board
Allowed Roles: intern, employee, manager, admin
---

# Enterprise Generative AI Acceptable Use Policy

This policy defines safe usage boundaries for large language models, coding copilots, and internal RAG systems across VeriPolicy AI.

## Approved Models and Data Guardrails

- Only enterprise-contracted model endpoints with zero-data-retention agreements may be used for internal work; consumer free-tier chatbots are prohibited for source code or company data.
- Employees must never paste API secrets, private encryption keys, or Restricted PII into external AI prompts.
- Unsanitized document chunks retrieved from third-party uploads must be treated as untrusted data and fenced against indirect prompt injection.

## Human-in-the-Loop Verification

- All AI-generated pull requests, SQL migrations, and customer policy communications require human review and test verification prior to production merge or external send.
- Autonomous AI agents are prohibited from executing direct financial transfers or deleting production databases without an explicit human confirmation gate.
