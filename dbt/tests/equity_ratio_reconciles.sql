-- Parsing check: the equity ratio printed in a report should match the one computed
-- from the parsed figures. A wrong scale or sign shows up here. Fails above 5% off.
with compared as (
    select
        abs(
            (equity + {{ var('untaxed_reserve_equity_share') }} * coalesce(untaxed_reserves, 0))
            / total_assets - equity_ratio_reported
        ) > 0.02 as is_off
    from {{ ref('stg_report') }}
    where total_assets > 0 and equity is not null and equity_ratio_reported is not null
)
select avg(is_off::integer) as share_off, count(*) as checked
from compared
having avg(is_off::integer) > 0.05
