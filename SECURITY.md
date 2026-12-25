# Security Policy

## Project scope

Monte Carlo Research Laboratory is an educational computational
research project built around hypothetical financial models and
synthetic simulation data.

The application does not require brokerage credentials, financial
records, payment information or live market data.

## Supported versions

Security maintenance focuses on the latest published release
and the current main branch.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting feature when available.

If private reporting is unavailable, open a general issue requesting
a confidential reporting channel without disclosing sensitive
technical details.

Please include the following information in a private report.

- Affected component or module
- Relevant application version
- Description of the observed behavior
- Potential impact
- Operating system and Python version

Do not include passwords, access tokens, personal financial
information or other sensitive data.

## Security practices

The repository incorporates the following engineering practices.

- Automated numerical and application testing
- Continuous integration
- Dependency monitoring
- Explicit parameter validation
- Bounded interactive simulation workloads
- Reproducible computational experiments
- Separation of application logic and numerical models

## Data handling

The research application uses synthetic observations generated
from user-defined numerical parameters.

Users should avoid entering confidential or personally identifiable
information into the application.

## Maintenance

Security-related changes are evaluated alongside numerical
correctness, dependency compatibility and application stability.

Automated validation cannot guarantee the absence of vulnerabilities.

## Project resources

- [Repository](https://github.com/LakshSuri/monte-carlo-simulator)
- [Security advisories](https://github.com/LakshSuri/monte-carlo-simulator/security/advisories)
- [Release history](https://github.com/LakshSuri/monte-carlo-simulator/releases)
