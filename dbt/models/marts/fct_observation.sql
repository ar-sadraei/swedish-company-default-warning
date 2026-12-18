-- One row per company and filing year: what was known on the day the report
-- was certified, and whether the company went bankrupt within the horizon.

with report as (

    -- The certificate date is the earliest day the figures could have been public.
    -- Using the fiscal year end instead would let the model see the future.
    select *, certificate_date as observed_date
    from {{ ref('stg_report') }}
    where certificate_date is not null
      and certificate_date >= fiscal_end

),

latest_per_filing_year as (

    select *
    from report
    qualify row_number() over (
        partition by orgnr, filing_year
        order by fiscal_end desc, observed_date desc, source_file
    ) = 1

),

at_risk as (

    select
        r.*,
        c.registered_date,
        c.deregistered_date,
        c.deregistration_reason,
        c.bankruptcy_start_date,
        cast(r.observed_date + interval ({{ var('horizon_months') }}) month as date) as horizon_end
    from latest_per_filing_year as r
    inner join {{ ref('stg_company') }} as c using (orgnr)
    -- drop companies already gone, or already bankrupt, when the report was certified
    where (c.deregistered_date is null or c.deregistered_date > r.observed_date)
      and (c.bankruptcy_start_date is null or c.bankruptcy_start_date > r.observed_date)

),

labelled as (

    select
        *,
        coalesce(bankruptcy_start_date <= horizon_end, false)
            or coalesce(deregistration_reason = 'KKAV' and deregistered_date <= horizon_end, false)
            as went_bankrupt
    from at_risk
    -- only rows whose whole horizon has passed
    where horizon_end <= date '{{ var("data_as_of") }}'

)

select
    orgnr || '-' || filing_year as observation_id,
    orgnr,
    filing_year,
    source_file,  -- the weekly file the report came from, to match its text
    observed_date,
    horizon_end,

    went_bankrupt::integer as label,
    case
        when went_bankrupt then 'bankruptcy'
        when deregistered_date <= horizon_end and deregistration_reason = 'FUAV' then 'merger'
        when deregistered_date <= horizon_end and deregistration_reason = 'LIAV' then 'liquidation'
        when deregistered_date <= horizon_end then 'other_exit'
        else 'none'
    end as exit_type,
    -- A concluded bankruptcy keeps only its end date. One that ends shortly after the
    -- horizon may have started inside it, so training leaves these rows out.
    not went_bankrupt
        and coalesce(
            deregistration_reason = 'KKAV'
            and deregistered_date <= horizon_end + interval ({{ var('ambiguous_months') }}) month,
            false
        ) as is_ambiguous,

    -- Only for bankruptcies with no start date. A short gap means the case may already
    -- have been running when the report was certified (not a model feature).
    case when went_bankrupt and bankruptcy_start_date is null
        then date_diff('day', observed_date, deregistered_date)
    end as days_to_end_without_start,

    date_diff('day', registered_date, observed_date) / 365.25 as company_age_years,
    date_diff('day', fiscal_end, observed_date) as days_to_certificate,
    date_diff('month', fiscal_start, fiscal_end) + 1 as fiscal_year_months,
    case when currency = 'SEK' and total_assets > 0 then ln(total_assets) end as log_total_assets,
    equity / nullif(total_assets, 0) as equity_ratio,
    (equity + {{ var('untaxed_reserve_equity_share') }} * coalesce(untaxed_reserves, 0))
        / nullif(total_assets, 0) as adjusted_equity_ratio,
    result_after_financial / nullif(total_assets, 0) as return_on_assets,
    cash / nullif(total_assets, 0) as cash_to_assets,
    current_liabilities / nullif(total_assets, 0) as current_liabilities_to_assets,
    net_turnover / nullif(total_assets, 0) as turnover_to_assets,
    total_assets / nullif(total_assets_prev, 0) - 1 as asset_growth,
    (equity - equity_prev) / nullif(total_assets, 0) as equity_change_to_assets,
    (net_profit < 0)::integer as is_loss,
    (net_profit < 0 and net_profit_prev < 0)::integer as two_years_of_losses,
    (equity < 0)::integer as has_negative_equity,
    -- simplified form of the legal trigger for a control balance sheet
    (equity < 0.5 * share_capital)::integer as equity_below_half_share_capital,
    employees

from labelled
