select
    payment_id,
    order_id,
    payment_method,
    card_type,
    amount
from {{ source('shop', 'payments') }}
