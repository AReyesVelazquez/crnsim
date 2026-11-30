# Getting started

## Installation

Clone or download the repository, then install in editable mode:

```bash
pip install -e .
```

## Minimal example

```python
from crnsim import CRN

crn = CRN(
    species=["A", "B"],
    reactions=[
        ("A", "B", 0.1),
        ("B", "A", 0.2),
    ],
)

print(crn.meanfield_rhs([0.4, 0.6], N=1))
```

## Next steps

The tutorial pages will show how to run FLCA, SSA, moment closures, and produce comparison plots.