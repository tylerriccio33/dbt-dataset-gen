select
    address_id,
    customer_id,
    street_address,
    city,
    zip_code,
    latitude,
    longitude
from {{ source('shop', 'addresses') }}
