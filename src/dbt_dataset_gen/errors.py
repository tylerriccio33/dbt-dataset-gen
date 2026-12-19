class DatasetGenError(Exception):
    """Base error for dbt-dataset-gen."""


class ManifestError(DatasetGenError):
    """The manifest is missing, malformed or inconsistent."""


class ImpossibleConstraintError(DatasetGenError):
    """No data can satisfy all the declared constraints."""


class CyclicRelationshipError(DatasetGenError):
    """Relationships between sources form a cycle."""


class DatasetGenWarning(UserWarning):
    """Base warning for dbt-dataset-gen."""


class UntypedColumnWarning(DatasetGenWarning):
    """A column has no data_type, so its name decides the type."""


class UnknownTypeWarning(DatasetGenWarning):
    """The parser does not know a data_type, so the column falls back to VARCHAR."""


class UnsupportedTestWarning(DatasetGenWarning):
    """The generator does not guarantee that a test passes."""


class UnresolvableRelationshipWarning(DatasetGenWarning):
    """A relationship points outside the selected sources."""


class CheckConstraintWarning(DatasetGenWarning):
    """Some rows do not satisfy a check constraint."""


class RepeatingIdWarning(DatasetGenWarning):
    """An id column without a unique test cannot be unique, so its values may repeat."""
