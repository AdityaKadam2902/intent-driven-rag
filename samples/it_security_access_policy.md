---
Title: Enterprise IT Security and Access Control Policy
Version: 2.1
Status: Published
Is Active: Active
Category: Security
Effective Date: 2026-02-01
Owner: Information Security (InfoSec)
Allowed Roles: employee, manager, admin
---

# Enterprise IT Security and Access Control Policy

This standard defines authentication, credential rotation, remote access, and privileged production access requirements for VeriPolicy AI systems.

## Authentication and Credential Hygiene

- Multi-factor authentication (MFA) using FIDO2 hardware keys or WebAuthn passkeys is mandatory for all SSO-connected corporate applications.
- SMS-based one-time passwords are prohibited as an MFA factor for production or source-code repositories.
- Service account API keys and database credentials must rotate every 90 calendar days via the Secrets Vault automation pipeline.

## Production Environment Break-Glass Access

- Standing interactive SSH or root shell access to production databases is prohibited under normal operations.
- Temporary break-glass production access requires dual approval from BOTH the On-Call Engineering Lead AND the Security Operations Manager, and automatically expires after 4 hours.
- All break-glass terminal sessions must stream immutable audit logs to the SIEM cluster.

## Endpoint Protection and Removable Media

- Full-disk encryption (FileVault or BitLocker) and automated 5-minute screen-lock timeouts are enforced via MDM on all corporate endpoints.
- Unencrypted USB flash drives and external hard disks are blocked from writing corporate data.
