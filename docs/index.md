# Welcome to CRNSim

CRNSim is a Python library for simulating and analysing chemical reaction networks.

## What it does

- Symbolic construction of CRNs
- Numerical integration of the chemical master equation
- FLCA simulation
- SSA trajectories
- Moment closure
- Publication-quality plotting

## Quick example

```python
from crnsim import CRN, sim_crn, plot_crn

crn = CRN(
    species=["A", "B"],
    reactions=[
        ("0", "A", 1.0),
        ("A", "B", 0.1),
        ("B", "0", 0.05),
    ],
)

data = sim_crn(crn, n0=(5, 0), t_max=20)
plot_crn(data, species_idx=[0, 1], title_str="quickstart")
```

See the [Getting started](getting_started.md) page for installation.