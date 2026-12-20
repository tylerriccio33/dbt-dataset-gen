import logging
from dataclasses import dataclass

_LOGGER = logging.getLogger(__name__)
logging.getLogger("dbt_dataset_gen").addHandler(logging.NullHandler())


@dataclass(frozen=True)
class Decision:
    """A conclusion about a table, or about its column `subject`, with the evidence for it.

    A rejected decision is a candidate that the evidence spoke against, or that gave way to
    stronger metadata.
    """

    table: str
    subject: str | None
    conclusion: str
    evidence: tuple[str, ...] = ()
    rejected: bool = False

    def __str__(self) -> str:
        """Return one line like `raw.acct_hist: history (eff_dt starts validity)`."""
        where = self.table if self.subject is None else f"{self.table}.{self.subject}"
        why = f" ({'; '.join(self.evidence)})" if len(self.evidence) > 0 else ""
        return f"{where}: {self.conclusion}{why}"


class DecisionLog:
    """Collects decisions in order, and logs each one: rejected ones as DEBUG, the rest as INFO."""

    def __init__(self) -> None:
        """Start without any decision."""
        self._decisions: list[Decision] = []

    def add(self, *decisions: Decision | None) -> None:
        """Record decisions. None stands for nothing to decide."""
        for decision in decisions:
            if decision is not None:
                self._decisions.append(decision)
                _LOGGER.log(logging.DEBUG if decision.rejected else logging.INFO, "%s", decision)

    def close(self, table: str) -> None:
        """Say so if there is no conclusion about `table`."""
        if not any(d.table == table and not d.rejected for d in self._decisions):
            self.add(Decision(table, None, "nothing inferred from its names"))

    @property
    def decisions(self) -> tuple[Decision, ...]:
        """Everything recorded so far."""
        return tuple(self._decisions)
