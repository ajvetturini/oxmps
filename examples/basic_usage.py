from oxmps import create_mps_bash, SimulationInput, SimulationProtocol
from pathlib import Path

protocol = SimulationProtocol(name='min-relax-simulate')
protocol.add_minimization()
protocol.add_relaxation()
protocol.add_simulation()


# Read in input oxDNA top and dats
inputs = []
for file in Path('/path/to/input/top_and_dats').iterdir():
    inputs.append(SimulationInput(
            path_dat='/path/to/dat',
            path_top='/path/to/top',
            protocol=protocol,
            num_seeds=5,  # Specify num independent RNG sims of this input (default=1)
            use_retries=True,  # Setting this true adds a fallback mechanism for simulations that fail due to nucelotide-to-nucleotide distances subtly exceeding a threshold
            max_num_retries=3,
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