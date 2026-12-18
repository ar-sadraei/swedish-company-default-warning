-- Leakage guard: nobody may already be bankrupt or gone when we "predict" it.
select o.observation_id
from {{ ref('fct_observation') }} as o
inner join {{ ref('stg_company') }} as c using (orgnr)
where c.deregistered_date <= o.observed_date
   or c.bankruptcy_start_date <= o.observed_date
