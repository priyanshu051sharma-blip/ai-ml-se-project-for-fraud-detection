# Sentinel sample financial-crime review playbook

Document status: illustrative product demonstration, not an approved bank policy.
Owner: Sentinel research workspace. Review and replace with institution-approved
procedures before operational use.

## Purpose and decision boundaries

This playbook describes a cautious workflow for investigating model-generated
transaction review signals. A model score is a prioritization signal, not a
finding of fraud, a sanctions match, an allegation, or a reason by itself to
block, decline, freeze, or report a transaction. Synthetic demonstration
transactions are not real customer activity. An authorized human investigator
must independently validate evidence and follow the institution's current
policies, legal obligations, escalation rules, and customer-protection
requirements.

## Initial alert triage

1. Confirm the transaction identifier, event time, currency, channel, model
   version, score, decision threshold, source system, and whether the record is
   synthetic, replayed, or production-originated. Do not treat a demo-feed
   record as customer activity.
2. Read the model explanation and inspect the input fields used by that model.
   Contributions describe the model output, not causality or intent. Check
   missing values, unusual units, stale balances, duplicate events, and
   upstream data-quality problems.
3. Independently review account history, customer context, device and access
   telemetry, counterparty context, and prior case outcomes only through
   authorized systems. This prototype does not connect to those systems.
4. Record the evidence checked, its source and time, investigator actions, and
   a reasoned disposition. Escalate or close only under approved internal
   procedures. Preserve an audit trail and restrict sensitive data to
   authorized staff.
5. Do not use a fuzzy score as a second probability. It is a separate,
   uncalibrated heuristic. Conflicting model and fuzzy signals should trigger
   careful review, not automatic adverse action.

## Illustrative synthetic scenarios

The following are fictional examples for interface demonstrations. They are
not sourced from customers and are not ground-truth evidence.

### Example A: transfer with a balance shortfall

Synthetic input: TRANSFER, amount 24,000, origin balance before transaction
5,500, destination balance before transaction 800.

Potential review context: the requested transfer amount exceeds the recorded
origin balance, which can be a data-quality or behavioral signal worth
checking. Confirm balance timing, currency, ledger semantics, transaction
limits, and authorized account context. This feature alone does not establish
fraud.

### Example B: large cash-out after unusual activity

Synthetic input: CASH_OUT, amount 85,000, origin balance before transaction
92,000, destination balance before transaction 0.

Potential review context: a large cash-out may merit comparison with prior
account behavior, recent authentication events, and channel context. Those
external facts are not available to this prototype. Amount or transaction
type alone is not evidence of wrongdoing.

### Example C: ordinary payment with no corroborating evidence

Synthetic input: PAYMENT, amount 75, origin balance before transaction 1,200,
destination balance before transaction 340.

Potential review context: a model score may still cross a threshold because
of statistical associations or data limitations. Review the explanation,
check data quality, and do not infer fraud from a score without corroboration.

## Model and demonstration limitations

The current application uses a publisher-described synthetic dataset with
weak held-out fraud ranking. Some evaluation runs detected few or no positive
test examples. The demo feed is locally generated and is not a payment-network
connection. The application does not implement transaction authorization,
sanctions screening, identity and access management, case-management
integration, regulatory reporting, service-level objectives, or production
security controls.

## Investigator response format

For each inquiry, distinguish: (a) observed transaction fields and source,
(b) model probability, threshold, decision, and model version, (c) top
explanation contributions and their limitations, (d) retrieved policy
citations, (e) unknown or unavailable external context, and (f) next steps
that require an authorized human. Never convert missing evidence into a
positive fraud claim.
