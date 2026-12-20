"""Real codes with their descriptions, by what they classify, as data."""


def _list(text: str) -> tuple[tuple[str, str], ...]:
    """Return the pairs in `CODE Description, CODE Description`."""
    pairs = [item.strip().partition(" ") for item in text.split(",")]
    return tuple((code, description) for code, _, description in pairs)


# At most eight each, the usual ones first. A longer name ends in one of these: `txn_status` is a
# kind of `status`.
KNOWN_CODES: dict[str, tuple[tuple[str, str], ...]] = {
    stem: _list(text)
    for stem, text in {
        # accounts and products
        "account_type": "CHK Checking, SAV Savings, MMA Money Market, CD Certificate of Deposit, "
        "IRA Individual Retirement, LOC Line of Credit, LN Loan, CC Credit Card",
        "account_status": "A Active, C Closed, D Dormant, F Frozen, P Pending, R Restricted",
        "product": "DDA Demand Deposit Account, SAV Savings Account, MMA Money Market Account, "
        "COD Certificate of Deposit, MTG Residential Mortgage, HEL Home Equity Loan, "
        "AUT Auto Loan, CRD Credit Card",
        "product_type": "DEP Deposit, LOAN Loan, CARD Card, INV Investment, INS Insurance, "
        "TRST Trust",
        "product_category": "RET Retail, COM Commercial, WLTH Wealth, SMB Small Business",
        # transactions and payments
        "transaction_type": "DEP Deposit, WDL Withdrawal, XFR Transfer, PMT Payment, POS Purchase, "
        "FEE Fee, INT Interest, REV Reversal",
        "transaction_status": "P Pending, C Completed, F Failed, R Reversed, X Cancelled",
        "transaction_category": "DEP Deposits, PAY Payments, PUR Purchases, FEE Fees and Charges",
        "payment_method": "ACH ACH Transfer, WIRE Wire Transfer, CHK Check, CARD Debit Card, "
        "CASH Cash, RTP Real-Time Payment, ZEL Zelle",
        "payment_type": "PRN Principal, INT Interest, ESC Escrow, FEE Fee, REG Regular, XTR Extra",
        "payment_status": "S Scheduled, P Pending, C Cleared, R Returned, X Cancelled",
        "payment_frequency": "W Weekly, B Biweekly, M Monthly, Q Quarterly, A Annual",
        "frequency": "D Daily, W Weekly, M Monthly, Q Quarterly, A Annual",
        "channel": "BRN Branch, ATM ATM, WEB Online Banking, MOB Mobile App, IVR Phone Banking, "
        "CCT Contact Center, API Partner API",
        "debit_credit": "D Debit, C Credit",
        # cards
        "card_type": "DEB Debit Card, CRD Credit Card, PRE Prepaid Card, ATM ATM Card, "
        "VIR Virtual Card",
        "card_network": "VISA Visa, MC Mastercard, AMEX American Express, DISC Discover",
        "card_status": "A Active, B Blocked, L Lost, S Stolen, E Expired, C Closed",
        # loans
        "loan_type": "MTG Mortgage, HEL Home Equity Loan, HEQ Home Equity Line of Credit, "
        "AUT Auto Loan, PER Personal Loan, STU Student Loan, SBA Small Business Loan, "
        "CRE Commercial Real Estate",
        "loan_status": "C Current, D Delinquent, F Default, P Paid Off, W Written Off, "
        "B Bankruptcy",
        "collateral_type": "RE Real Estate, VEH Vehicle, SEC Securities, CSH Cash, EQP Equipment, "
        "INV Inventory",
        # parties
        "customer_type": "IND Individual, JNT Joint, SOL Sole Proprietor, CRP Corporation, "
        "LLC Limited Liability Company, TRU Trust, NPO Nonprofit, GOV Government",
        "party_type": "PER Person, ORG Organization, TRU Trust, GOV Government",
        "customer_status": "A Active, I Inactive, P Prospect, D Deceased, B Blocked",
        "customer_segment": "MASS Mass Market, AFFL Mass Affluent, HNW High Net Worth, "
        "SMB Small Business, CORP Corporate",
        "risk_rating": "L Low, M Medium, H High, C Critical",
        "address_type": "HOM Home, MAI Mailing, BUS Business, PRV Previous, TMP Temporary",
        "phone_type": "M Mobile, H Home, W Work, F Fax",
        # anywhere
        "status": "A Active, I Inactive, P Pending, C Closed",
        "country": "US United States, CA Canada, MX Mexico, GB United Kingdom, DE Germany, "
        "FR France, IN India, JP Japan",
        "currency": "USD US Dollar, EUR Euro, GBP Pound Sterling, CAD Canadian Dollar, "
        "JPY Japanese Yen, CHF Swiss Franc, AUD Australian Dollar, MXN Mexican Peso",
        "state": "CA California, TX Texas, NY New York, FL Florida, IL Illinois, PA Pennsylvania, "
        "OH Ohio, GA Georgia",
        "language": "en English, es Spanish, fr French, de German, zh Chinese, pt Portuguese, "
        "ja Japanese, vi Vietnamese",
        "zip": "10001 New York, 60601 Chicago, 94105 San Francisco, 77002 Houston, 30303 Atlanta, "
        "33131 Miami, 02110 Boston, 98101 Seattle",
    }.items()
}
for _alias, _stem in (
    ("nation", "country"),
    ("province", "state"),
    ("postal", "zip"),
    ("card_brand", "card_network"),
    ("risk_level", "risk_rating"),
    ("credit_debit", "debit_credit"),
    ("client_type", "customer_type"),
):
    KNOWN_CODES[_alias] = KNOWN_CODES[_stem]
