"""How different are companies that filed digitally from those that did not?

Run after ./run.sh. Cohort: limited companies registered at least a year earlier and alive
on 1 January of the filing year. Outcome: bankruptcy in that year or the two after.
"""
from pathlib import Path

import duckdb

db = duckdb.connect(str(Path(__file__).resolve().parent.parent / "data" / "warehouse.duckdb"), read_only=True)
print("year | companies | % filed | bankrupt % all / filers / non-filers | % of bankruptcies with a report")
for year in (2021, 2022):
    row = db.sql(f"""
        with cohort as (
            select orgnr,
                coalesce(deregistration_reason = 'KKAV' and deregistered_date <= date '{year + 2}-12-31', false)
                or coalesce(bankruptcy_start_date between date '{year}-01-01' and date '{year + 2}-12-31', false)
                    as bust
            from stg_company
            where registered_date < date '{year - 1}-01-01'
              and (deregistered_date is null or deregistered_date >= date '{year}-01-01')
        ), filers as (select distinct orgnr from stg_report where filing_year = {year})
        select count(*), 100 * avg((f.orgnr is not null)::int), 100 * avg(bust::int),
               100 * avg(bust::int) filter (where f.orgnr is not null),
               100 * avg(bust::int) filter (where f.orgnr is null),
               100 * sum((bust and f.orgnr is not null)::int) / sum(bust::int)
        from cohort left join filers as f using (orgnr)
    """).fetchall()[0]
    print(f"{year} | {row[0]:,} | {row[1]:.1f} | {row[2]:.2f} / {row[3]:.2f} / {row[4]:.2f} | {row[5]:.1f}")
