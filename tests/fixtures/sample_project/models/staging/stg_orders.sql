select
    order_id,
    customer_id,
    shipping_address_id,
    status,
    order_date,
    amount,
    currency
from {{ source('shop', 'orders') }}
