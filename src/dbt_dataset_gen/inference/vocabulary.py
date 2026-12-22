"""Warehouse and banking words as data, for the names of columns and tables."""

from dataclasses import dataclass


def _spell(**words: str) -> dict[str, str]:
    """Return each abbreviation mapped to its word, from `word="abbreviation abbreviation"`."""
    return {abbr: word for word, abbrs in words.items() for abbr in abbrs.split()}


# Abbreviations with one meaning wherever they occur.
ABBREVIATIONS = _spell(
    # parties and places
    account="acct",
    address="addr",
    beneficiary="bnfcy benef",
    branch="br brn brnch",
    client="clnt",
    country="ctry cntry",
    county="cnty",
    customer="cust cstmr",
    department="dept",
    employee="emp",
    event="evt",
    manager="mgr",
    merchant="mrch mrcht mcht",
    officer="ofcr",
    organization="org organisation",
    phone="phn telephone tel",
    region="rgn",
    vendor="vndr",
    # products and activity
    agreement="agmt agrmt",
    channel="chnl",
    collateral="collat",
    language="lang",
    mortgage="mtg mtge",
    payment="pmt pymt",
    product="prod",
    statement="stmt",
    transaction="txn trxn trx tran trans",
    transfer="xfer trnsfr",
    # measures
    amount="amt",
    available="avail",
    average="avg",
    balance="bal",
    count="cnt",
    currency="ccy crncy",
    limit="lmt",
    percent="pct percentage",
    price="prc",
    principal="prin",
    quantity="qty",
    rate="rt",
    total="tot",
    # descriptors
    category="catg ctgy",
    code="cd",
    comment="cmnt cmt",
    description="desc dsc descr",
    flag="flg",
    name="nm",
    number="nbr nmbr",
    reason="rsn",
    sequence="seq",
    source="src",
    status="stat sts stts",
    text="txt",
    type="typ",
    # dates
    application="appl",
    approval="aprv apprv apvl apprvl",
    begin="beg bgn",
    created="crt crte cre",
    date="dt dte",
    datetime="dttm dtm",
    effective="eff",
    issue="iss",
    time="tm",
    timestamp="ts tms tmst tmstmp tstmp",
    updated="upd updt",
    year="yr",
    month="mth mnth",
    quarter="qtr",
    week="wk",
    # order
    first="fst frst",
    last="lst",
    next="nxt",
    previous="prev prv",
)


@dataclass(frozen=True)
class Meaning:
    """What an abbreviation stands for next to certain words.

    It applies in front of a word in `before`, behind one in `after`, or as the `last` word.
    Without any condition, it always applies.
    """

    word: str
    before: frozenset[str] = frozenset()
    after: frozenset[str] = frozenset()
    last: bool = False

    def applies(self, previous: str | None, following: str | None) -> bool:
        """Return whether the neighbours, None at the edge of the name, give this meaning."""
        conditional = len(self.before) + len(self.after) > 0 or self.last
        return (
            not conditional
            or (self.last and following is None)
            or following in self.before
            or previous in self.after
        )


def _meaning(word: str, before: str = "", after: str = "", *, last: bool = False) -> Meaning:
    return Meaning(word, frozenset(before.split()), frozenset(after.split()), last)


_DATED = "date datetime timestamp time by user"
_MONEY = "amount balance count total"
_LOAN = "officer type status rate id account payment transaction number code mstr hist dly"
_CURR = (
    _meaning("currency", "code iso symbol abbr name id key", last=True),
    _meaning("current"),
)

# Abbreviations whose neighbours decide the meaning: the first one that applies wins, and the word
# stays as it is if none does. Conditions use the full words.
AMBIGUOUS: dict[str, tuple[Meaning, ...]] = {
    "cat": (_meaning("cat", "breed"), _meaning("category")),
    "chg": (_meaning("changed", _DATED), _meaning("charge", "amount code type")),
    "cls": (_meaning("close", _DATED),),
    "cr": (
        _meaning("created", _DATED),
        _meaning("credit", f"{_MONEY} card limit line score rating dr debit flag ind"),
        _meaning("credit", after="dr debit"),
    ),
    "curr": _CURR,
    "cur": _CURR,
    "del": (_meaning("deleted", f"{_DATED} flag ind"),),
    "dr": (
        _meaning("debit", f"{_MONEY} card cr credit flag ind"),
        _meaning("debit", after="cr credit"),
    ),
    "exp": (_meaning("expiry", f"{_DATED} month year"), _meaning("expense", "amount")),
    "ind": (_meaning("flag", last=True),),
    "indicator": (_meaning("flag", last=True),),
    "ins": (_meaning("inserted", _DATED), _meaning("insurance", "amount premium")),
    "int": (
        _meaning(
            "interest",
            f"{_MONEY} rate accrued earned paid due income expense type year month",
            last=True,
        ),
    ),
    "ln": (_meaning("line", after="address"), _meaning("loan", f"{_MONEY} {_LOAN}")),
    "mat": (_meaning("maturity", f"{_DATED} amount value year month"),),
    "mid": (_meaning("middle", "name initial"),),
    "mod": (_meaning("modified", _DATED),),
    "no": (_meaning("number", "of", last=True),),
    "num": (_meaning("number", "of", last=True),),
    "opn": (_meaning("open", _DATED),),
    "orig": (_meaning("origination", f"{_DATED} fee channel"), _meaning("original")),
    "per": (_meaning("period", "start begin end date type year month"),),
    "prd": (_meaning("period", "start begin end date year month"), _meaning("product")),
    # Street in front of the parts of an address line, else the state.
    "st": (
        _meaning("street", "name number address line line1 line2 direction suffix"),
        _meaning("start", _DATED),
        _meaning("state", "code abbr province tax", last=True),
    ),
    "strt": (_meaning("street", "name number address"), _meaning("start")),
    "sw": (_meaning("flag", last=True),),
    "yn": (_meaning("flag", last=True),),
}


def _stages(*stages: str) -> dict[str, int]:
    """Return the stage of each word, from the words of each stage in order."""
    return {word: stage for stage, words in enumerate(stages) for word in words.split()}


ROW_ENDS = frozenset({"end", "until", "to", "expiry", "expiration", "expires", "stop", "finish"})
_CLOSED = "close closed closure termination terminated cancelled canceled cancellation payoff"
_DELETED = "deleted deletion removed purged"

# Words in the order things happen. Dates with such a word, and otherwise the same name, stay in
# that order.
LIFECYCLES: tuple[dict[str, int], ...] = (
    _stages(
        "application applied applies",
        "approval approved",
        "start started begin began from open opened origination originated issue issued "
        "issuance booked booking",
        "effective",
        f"{' '.join(sorted(ROW_ENDS))} maturity matured {_CLOSED}",
    ),
    _stages(
        "created create creation inserted insert",
        "updated update modified changed",
        _DELETED,
    ),
    _stages("trade traded transaction", "post posted", "settle settled settlement"),
)
# What has not happened to most things yet.
RARE_STAGES = frozenset(f"{_CLOSED} {_DELETED}".split())
# What may well lie ahead, unlike everything else in a lifecycle.
FUTURE_STAGES = ROW_ENDS | {"maturity"}
# These words name a kind of date and say nothing about which lifecycle it belongs to.
DATE_WORDS = frozenset({"date", "datetime", "timestamp", "time", "at", "on", "last"})
# Words in the name of a date that say it is the period of a row, like `as_of_dt` or `rpt_mth`.
PERIOD_WORDS = frozenset({
    "period", "snapshot", "snap", "business", "bus", "reporting", "report", "rpt", "eod", "eom",
    "asof", "fiscal", "calendar", "cal", "yyyymm", "yyyymmdd", "weekday", "wkday", "week",
    "weekly", "month", "monthly", "quarter", "quarterly", "year", "yearly", "annual",
})  # fmt: skip


def _roles(**parts: str) -> dict[str, str]:
    """Return each word mapped to the part it names, from `part="word word"`."""
    return {word: part.replace("_", " ") for part, words in parts.items() for word in words.split()}


# Words in front of an id that say which part the other row plays: `orig_txn_id`, `mgr_emp_id`.
ROLE_WORDS = _roles(
    the_original_one="original reversal reversed",
    a_parent="parent root head top ultimate master",
    a_child="child sub",
    the_one_before="previous prior old former",
    the_one_after="next new replacement successor surviving merged",
    a_related_one="related rel rltd rlt linked link associated assoc other",
    one_of_several="primary secondary joint co main alternate alt first second last latest left "
    "right",
    where_it_comes_from="from source origin originating sender payer remitter",
    where_it_goes="to target tgt destination dest receiver recipient payee beneficiary",
    a_side_of_the_entry="dr cr debit credit offset contra",
    who_acts="by manager supervisor owner holder approver reviewer creator referrer referring "
    "introducer guarantor sponsor agent broker",
    what_it_serves="bill billing ship shipping mailing home sold",
)
# Pairs of those words whose ids differ in a row: money moves from one account to another.
PAIRED_ROLES = (
    ("from", "to"),
    ("source", "target"),
    ("source", "tgt"),
    ("source", "destination"),
    ("source", "dest"),
    ("origin", "destination"),
    ("dr", "cr"),
    ("debit", "credit"),
    ("sender", "receiver"),
    ("payer", "payee"),
)
