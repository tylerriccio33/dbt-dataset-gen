select
    customer_id,
    first_name,
    last_name,
    lower(email) as email,
    phone_number,
    state,
    country_code,
    loyalty_tier,
    is_active,
    signup_at
from {{ source('shop', 'customers') }}
