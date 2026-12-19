select
    cast(customer_id as integer) as customer_id,
    segment_cd,
    email,
    effective_date,
    end_date
from {{ source('shop', 'customer_history') }}
