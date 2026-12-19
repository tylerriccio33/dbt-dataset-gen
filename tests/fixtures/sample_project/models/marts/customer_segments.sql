select
    c.customer_id,
    c.email,
    h.segment_cd,
    h.effective_date,
    h.end_date
from {{ ref('stg_customers') }} as c
inner join {{ ref('stg_customer_history') }} as h using (customer_id)
