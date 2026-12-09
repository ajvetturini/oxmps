"""
This script runs a benchmark analysis of a system of your choice on the hardware you choose.

Note that simulation times run-to-run will have some slight variance, but generally this benchmarking script is to find
out how many MD simulations can fit comfotably on a single GPU
"""
import json
from pathlib import Path
import subprocess
from time import perf_counter

from oxmps import create_mps_bash, SimulationInput, SimulationProtocol

def run_benchmark(
        num_parallel: int,
        path_top: str | Path,
        path_dat: str | Path,
        *,
        oxdna_executable: str | Path = 'oxDNA',
        cuda_device: int = 2,
        steps: int = 1_000_000,
        output_directory: str | Path = 'output_files',
) -> float:
    """Return batch execution time in seconds, including MPS startup and shutdown."""
    if isinstance(num_parallel, bool) or not isinstance(num_parallel, int) or num_parallel < 1:
        raise ValueError('num_parallel must be a positive integer')

    output = Path(output_directory).resolve() / f'parallel_{num_parallel}'
    protocol = SimulationProtocol('sim-benchmark')
    protocol.add_simulation(steps=steps, print_conf_interval=250_000)  # Sim parameters don't matter as much, this should ~scale linearly

    create_mps_bash(
        simulation_inputs=[SimulationInput(path_dat, path_top, protocol, num_seeds=num_parallel)],
        oxdna_executable_path=oxdna_executable,
        # You must install oxDNA and specify where it is built (i.e., run `which oxDNA` in terminal if you set the alias)
        output_directory=output,  # Where to store copies of input files + bash script to run
        num_parallel_simulations=num_parallel,
        # Specify number of simulations to place in parallel, you must determine this as it is oxDNA system and hardward (GPU)-dependent
        cuda_device=cuda_device,  # Specify which GPU to place these simulations onto
        use_retries=False,
    )

    # Automate the running of the script and return the time to finish running
    started = perf_counter()
    subprocess.run(['bash', 'run_all_simulations.sh'], cwd=output, check=True)
    return perf_counter() - started

if __name__ == '__main__':
    # Input the system you are interested in benchmarking. This should be a system you have previously simulated as this
    # benchmark is strictly looking at the MD (GPU) simulation timing
    system_top = Path('system_simulated.top')
    system_dat = Path('system_simulated.dat')
    oxDNA_executable = 'oxDNA'
    cuda_device = 2
    simulation_steps = 1_000_000

    # This benchmark will sweep until 10 simulations in parallel but you can change this
    all_times = {}
    for num_parallel in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:
        print(f'Running {num_parallel} parallel simulations...')
        elapsed = run_benchmark(num_parallel, system_top, system_dat,
                                oxdna_executable=oxDNA_executable, cuda_device=cuda_device,
                                steps=simulation_steps)

        throughput = num_parallel * simulation_steps / elapsed
        all_times[num_parallel] = (elapsed, throughput)

        with open('benchmark_times.json', 'w') as f:
            json.dump(all_times, f, indent=2)
