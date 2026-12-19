-- The history declares no relationship, so only the matching names make it join.
select h.customer_id
from {{ ref('stg_customer_history') }} as h
left join {{ ref('stg_customers') }} as c
    on h.customer_id = c.customer_id and h.segment_cd in (select segment_cd from {{ ref('stg_customers') }})
where c.customer_id is null and h.segment_cd is not null
union all
select customer_id
from {{ ref('customer_segments') }}
where end_date < effective_date
