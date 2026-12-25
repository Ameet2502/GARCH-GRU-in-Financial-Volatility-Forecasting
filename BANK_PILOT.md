# Bank pilot pack

**Ready for:** a shadow pilot beside a bank's existing VaR, with no effect on limits or capital.
**Not ready for:** driving real limits or capital. That needs the bank's own independent validation, a licensed data feed and an approved owner inside the bank.

## 1. Scope

| Item | Pilot |
|---|---|
| Output | 95% and 99% one-day VaR, 97.5% Expected Shortfall |
| Position | long S&P 500 |
| Use | compare with the bank's current VaR each day; no decisions |
| Length | 250 trading days after 8 September 2026 (about one year) |
| Official number | GJR-GARCH formula with VIX |
| In shadow | the same formula with a neural correction |
| If the VIX fails | GARCH(1,1) on prices only |

**An Indian book needs more.** This model is fitted to the S&P 500 and the US VIX. For NIFTY it must be refitted with India VIX and tested again before any pilot on Indian positions.

**Not for regulatory capital in India.** RBI's market risk capital Directions of September 2026 use the simplified standardised approach from 1 April 2027, not internal VaR models. This engine fits internal risk monitoring.

## 2. Roles

| Role | Who | Can do |
|---|---|---|
| Owner and developer | Ameet Badhei | train, document, stop the model |
| Independent validator | a person in the bank, to be named | review, approve, reject |
| Risk user | the bank's market risk team, to be named | read the numbers, report problems |
| Technology owner | to be named | data feed, access, backups |

The software enforces the split: the owner's approval of his own model is refused.

## 3. Rules set in advance

**Start:** the validator has read the validation report, the bank's data feed is connected, the API key is set and logs are kept on permanent storage.

**The neural correction may be put forward for approval only if, on new days:**

1. at least 250 trading days have passed,
2. it passes the 99% and 97.5% coverage tests,
3. its VaR/ES score beats the formula with p below 0.10.

If it fails after 250 days, keep the formula and drop the network.

**Stop and review when any of these happens** (the monitor checks them daily):

- 10 or more breaches of 99% VaR in 250 days (Basel red zone),
- more than 12 breaches at 99% or 30 at 97.5% in 250 days (Basel desk-level limits),
- a coverage test fails on a full 250-day window,
- the shadow model becomes significantly worse than the formula,
- a hash check fails: the engine then refuses to forecast.

**Kill switch:** `python -m volengine set-status vol-20261225-v2 --to BLOCKED --actor "<name>" --role owner --reason "<why>"`. The formula keeps running. To stop everything, stop the service and use the bank's current VaR.

## 4. RBI model risk guidance: what is covered

Based on RBI's [Guidance on Regulatory Principles for Model Risk Management, 2026](https://www.rbi.org.in/scripts/bs_viewcontent.aspx?Id=5240) (3 December 2026). This is the developer's reading, not legal advice; the bank's own policy decides.

| Topic (paragraph) | In this project | Left for the bank |
|---|---|---|
| Inventory (20 to 22) | registry with owner, status, dates and hashes; retired models kept | add to the bank's inventory |
| Risk tier (17 to 19) | none assigned | assign a tier |
| Documentation (23) | model card, test report, protocol, code | retention period |
| Development (25 to 27) | rules written first, point-in-time data, dated data hashes | data licence and data governance |
| Independent validation (28 to 32) | **not done**; developer tests only | validate before use; report to the committee |
| Stable, repeatable output (35) | same input gives the same output; tested | repeat in the bank's environment |
| Monitoring (36) | daily tests, warnings and automatic review status | who reads it, and when |
| Changes (37 to 40) | every change is a new locked bundle with a logged reason | approval authority |
| Fallback (41) | two simpler models, then the bank's own VaR | put in the continuity plan |
| Explainability (49) | official number is one line of arithmetic; the network appears as one multiplier | set the threshold |
| Self-updating models (51) | none: parameters are frozen; refit yearly as a new bundle | approve each refit |
| Override and kill switch (50, 56) | status change by anyone in the workflow, tested | rehearse it |

## 5. Daily routine

1. After the US close: `python -m volengine run-daily --portfolio <amount>`. It downloads nothing by itself; run `update-data` first or connect the bank's feed.
2. Read the result. `overall: REVIEW` goes to the validator the same day.
3. Copy the day's log hash outside the server.
4. Each month: `python -m volengine pilot`, and compare with the bank's current VaR.

## 6. Open items

| Item | Who |
|---|---|
| Name a validator and complete the independent validation | bank |
| Licensed price and VIX feed with timestamps | bank |
| Permanent storage for logs (the free public page loses them on restart) | bank technology |
| Security review of the server and API | bank technology |
| Refit on NIFTY and India VIX, if the pilot is for Indian positions | Ameet, then the validator |
