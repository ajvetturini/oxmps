from oxmps import create_mps_bash, SimulationInput, SimulationProtocol
from pathlib import Path

protocol = SimulationProtocol(name='min-relax-simulate')
protocol.add_minimization()
protocol.add_relaxation()
protocol.add_simulation(steps=1_000_000)  # Short sims just for verification


# Read in input oxDNA top and dats
inputs = []
seen = set()
for file in Path('example_inputs').iterdir():
    if file in seen: continue

    if file.suffix == '.dat':
        dat = file
        top = file.with_suffix('.top')
    else:
        top = file
        dat = file.with_suffix('.dat')

    seen.add(dat)
    seen.add(top)
    inputs.append(SimulationInput(
            path_dat=dat,
            path_top=top,
            protocol=protocol,
            num_seeds=3,  # Specify num independent RNG sims of this input (default=1)
            filename=None,  # OPTIONAL, default will be to the shared dat/top name
        )
    )

create_mps_bash(
    simulation_inputs=inputs,
    oxdna_executable_path='/path/to/oxdna',  # You must install oxDNA and specify where it is built (i.e., run `which oxDNA` in terminal if you set the alias)
    output_directory='output_files',  # Where to store copies of input files + bash script to run
    num_parallel_simulations=5,  # Specify number of simulations to place in parallel, you must determine this as it is oxDNA system and hardward (GPU)-dependent
    cuda_device=2,  # Specify which GPU to place these simulations onto
    use_retries=True,  # Setting this true adds a fallback mechanism for simulations that fail due to nucelotide-to-nucleotide distances subtly exceeding a threshold
    max_num_retries=3,
)