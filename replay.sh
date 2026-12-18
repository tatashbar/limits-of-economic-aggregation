#!/usr/bin/env bash
# Run every program from the repository root and compare its last line with RESULT: PASS.
# The figure programs rewrite the three figures in paper/. About 29 minutes in all.
cd "$(dirname "$0")" || exit 1
status=0
for f in \
    code/figures/collision_pair.py \
    code/figures/reversing_direction_path.py \
    code/figures/reform_path_errors.py \
    code/width/exact_width.py \
    code/two_thresholds/history_dimension.py \
    code/two_thresholds/effective_histories.py \
    code/two_thresholds/digit_spacings.py \
    code/two_thresholds/golden_count.py \
    code/rank_tests/clearing_examples.py \
    code/rank_tests/three_branches.py \
    code/rank_tests/reversing_direction.py \
    code/rank_tests/sparse_reports.py \
    code/rank_tests/recursive_dimension.py \
    code/rank_tests/sharpness_counts.py \
    code/certificates/finite_certificates.py \
    code/feedback/price_feedback.py \
    code/feedback/preannounced_reforms.py \
    code/feedback/all_budgets.py \
    code/supply/supply_slopes.py \
    code/saving/saving_dimensions.py \
    code/saving/entry_and_corrections.py \
    code/deposits/movable_atoms.py \
    code/deposits/deposit_constants.py \
    code/evidence/grid_ranks.py \
    code/evidence/exact_evidence.py \
    code/evidence/reform_benchmarks.py \
    code/social_security/cap_tables.py \
    code/social_security/cap_compression.py \
    code/appendices/ramp_eligibility.py \
    code/appendices/welfare_powers.py \
    code/appendices/digit_bookkeeping.py \
    code/appendices/projection_conventions.py \
    code/appendices/metric_estimate_exponents.py \
    code/appendices/pair_counts.py; do
    last=$(python3 -I -B "$f" | tail -1)
    echo "$f: $last"
    [ "$last" = "RESULT: PASS" ] || status=1
done
exit $status
