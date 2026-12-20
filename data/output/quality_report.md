# Claims Data Quality Report

As of: 2026-01-31

## Summary

| Measure | Value |
|---|---|
| Rows in | 25518 |
| Rows clean | 24380 |
| Rows rejected | 1138 |
| % kept | 95.54% |

## Rejects by reason

| Reason | Count | % of rows in |
|---|---|---|
| unparseable_value | 0 | 0.00% |
| missing_key_field | 126 | 0.49% |
| exact_duplicate_row | 127 | 0.50% |
| conflicting_claim_id | 254 | 1.00% |
| non_positive_amount | 127 | 0.50% |
| paid_before_service | 126 | 0.49% |
| future_service_date | 126 | 0.49% |
| unknown_member_id | 126 | 0.49% |
| outside_eligibility | 126 | 0.49% |

## Checks (in order applied)

1. unparseable_value: Dates must parse as dates and allowed_amount must be numeric.
2. missing_key_field: member_id and cpt_code must not be missing or blank.
3. exact_duplicate_row: Rows identical in every column: first copy kept, later copies rejected.
4. conflicting_claim_id: A claim_id on more than one (differing) row: all copies rejected.
5. non_positive_amount: allowed_amount must be greater than zero.
6. paid_before_service: paid_date must not be earlier than service_date.
7. future_service_date: service_date must not be after the as-of date.
8. unknown_member_id: member_id must exist in the members file.
9. outside_eligibility: service_date must fall within the member's eligibility window (inclusive).
