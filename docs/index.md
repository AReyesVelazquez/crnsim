# Welcome to CRNSim

CRNSim is a Python library for simulating and analysing chemical reaction networks.

## What it does

- **Build chemical reaction networks symbolically.**  
  Define species, complexes, and reactions, then inspect the CME, its adjoint, and the mass-action ODE system.

- **Solve the chemical master equation exactly on a finite Fock lattice.**  
  Propagate the full probability distribution using the Fock-lattice cellular automaton.

- **Run stochastic simulations.**  
  Generate trajectories with Gillespie’s Stochastic Simulation Algorithm.

- **Simulate continuum approximations.**  
  Integrate mean-field ODEs and higher-order moment-closure systems.

- **Explore probability fluxes.**  
  Identify the high-flux regions of the Fock lattice, where the system is most likely to be observed.

- **Create publication-quality plots.**  
  Compare FLCA, SSA, mean-field, and moment-closure results in a single figure.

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