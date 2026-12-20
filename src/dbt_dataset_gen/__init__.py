from importlib.metadata import version

from dbt_dataset_gen.api import GenerationReport, generate
from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.errors import (
    CheckConstraintWarning,
    CyclicRelationshipError,
    DatasetGenError,
    DatasetGenWarning,
    ImpossibleConstraintError,
    ManifestError,
    RepeatingIdWarning,
    UnknownTypeWarning,
    UnresolvableRelationshipWarning,
    UnsupportedTestWarning,
    UntypedColumnWarning,
)

__version__ = version("dbt-dataset-gen")

__all__ = [
    "CheckConstraintWarning",
    "CyclicRelationshipError",
    "DatasetGenError",
    "DatasetGenWarning",
    "Decision",
    "GenerationReport",
    "ImpossibleConstraintError",
    "ManifestError",
    "RepeatingIdWarning",
    "UnknownTypeWarning",
    "UnresolvableRelationshipWarning",
    "UnsupportedTestWarning",
    "UntypedColumnWarning",
    "__version__",
    "generate",
]
