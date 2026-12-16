class DatasetGenError(Exception):
    """Base error for dbt-dataset-gen."""


class ManifestError(DatasetGenError):
    """The manifest is missing, malformed or inconsistent."""


class ImpossibleConstraintError(DatasetGenError):
    """The declared constraints cannot all be satisfied."""


class CyclicRelationshipError(DatasetGenError):
    """Relationships between sources form a cycle."""


class DatasetGenWarning(UserWarning):
    """Base warning for dbt-dataset-gen."""


class UntypedColumnWarning(DatasetGenWarning):
    """A column has no data_type; its type was inferred from the name."""


class UnknownTypeWarning(DatasetGenWarning):
    """A data_type could not be parsed; VARCHAR was used."""


class UnsupportedTestWarning(DatasetGenWarning):
    """A test is not guaranteed by the generator."""


class UnresolvableRelationshipWarning(DatasetGenWarning):
    """A relationship points outside the selected sources."""


class CheckConstraintWarning(DatasetGenWarning):
    """A check constraint could not be fully satisfied."""
