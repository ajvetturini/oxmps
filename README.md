# oxMPS: Running oxDNA in parallel thru MPS service
This is a small Python package meant to assist the setup of oxDNA scripts for DNA origami-scale (i.e., GPU-based) simulations.
Overall, oxDNA is not memory-intensive, thus single GPUs can efficiently host many oxDNA simulations in parallel. The number of simulations to fully saturate a card is going to be card- and system-specific, but this package is meant to streamline the simulation setup + running of running parallelized instances of oxDNA simulations. I have only used / verified this code using oxDNA on an Ubuntu 20.04 server with a multi-GPU setup (4x RTX A6000 with 48GB VRAM), and I found that using mps enabled me to more efficiently use these high-memory cards to run multiple simulations in parallel for computational time-savings. 

## Requirements and Installation
Generally, this is a light package with no external requirements, it simply writes the proper oxDNA input and bash files from a programmatic interface. The bash file is configured to enable MPS when running the simulation to enable efficient process runtimes on a single GPU.

You can install this package by cloning:
```terminaloutput
git clone URL
** RECOMMENDED ** conda activate my_venv  # Use a virtual environment, Python >= 3.12
cd oxmps
pip install .
```

Note that this package requires that you have already installed [oxDNA](https://lorenzo-rovigatti.github.io/oxDNA/install.html). You will be providing a path to it using the ```FunctionName``` function so that the bash file creates writes the correct script pointing to the correct files.

## Basic Usage

```python
# Basic Functionality
from oxmps import create_mps_bash, SimulationInput, SimulationProtocol
from pathlib import Path

# Create a shared simulation protocol to use across all simulations.
# See the oxmps/protocols.py to see the default oxDNA parameters for this protocol below
# There is also a protocol.add_custom() functionality for further customizations to be made
protocol = SimulationProtocol(name='min-relax-simulate')
protocol.add_minimization()
protocol.add_relaxation()

# Note: if you were attempting to use forces within a simulation, you would
# need to create the protocol per-simulation to specify paths to the relevent forces files
protocol.add_simulation(
    use_retries=True,  # Sometimes a distance-to-distance error prevents a simulation from starting up from a very-close-to-relaxed structure. Setting this true adds a fallback mechanism to due short relaxation perturbations to inch the system into a proper input state for simulation
    max_num_retries=5,
)  


# Read in input oxDNA top and dats
inputs = []
for file in Path('/path/to/input/top_and_dats').iterdir():
    inputs.append(SimulationInput(
            path_dat='/path/to/dat',
            path_top='/path/to/top',
            protocol=protocol,
            num_seeds=5,  # Specify num independent RNG sims of this input (default=1)
            filename=None,  # OPTIONAL, default will be to the shared dat/top name
        )
    )

create_mps_bash(
    simulation_inputs=inputs, 
    oxdna_executable_path='/path/to/oxdna',
    output_directory='/path/to/output',  # Where to store copies of input files + bash script to run
    num_parallel_simulations=5,  # Specify number of simulations to place in parallel, you must determine this as it is oxDNA system and hardward (GPU)-dependent
    cuda_device=0,  # Specify which GPU to place these simulations onto
)
```

## Suggestions
If there are any suggestions / issues please let me know by opening an issue or emailing me at avetturi [at] andrew [dot] cmu [dot] edu. 