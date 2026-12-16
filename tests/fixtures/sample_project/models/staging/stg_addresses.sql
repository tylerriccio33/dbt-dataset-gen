select
    address_id as address_key,
    customer_id,
    street_address,
    city,
    zip_code,
    latitude,
    longitude
from {{ source('shop', 'addresses') }}
