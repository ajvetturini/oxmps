from copy import deepcopy
from pathlib import Path
import re
from shutil import copy2
import numpy as np

from .protocols import SimulationProtocol

class SimulationInput:
    """ A simulation input simply connects an input oxDNA topology / dat file with a specified simulation protocol
    and also accounts for the number of independent seeds to run for that simulation.

    Note that the use_retries / max_num_retries is used for the simulation-stage protocols. Sometimes, the MD simulation
    fails to start due to the nucleotide-to-nucleotide distance being subtly over an allowed threshold. A simple way
    to get around this is thru a quicky (i.e., ~500K step) backbone-enforced relaxation which is the default used here.
    Obviously, if you have an exotic SimulationProtocol defined, then use_retries might not be as-useful (and moreso it
    helps me).
    """
    def __init__(self,
                 path_dat: str | Path,
                 path_top: str | Path,
                 protocol: SimulationProtocol,
                 num_seeds: int = 1,
                 filename: str | None = None,
                 use_retries: bool = True,
                 max_num_retries: int = 3,
                 ):
        self.path_dat = Path(path_dat).resolve()
        self.path_top = Path(path_top).resolve()
        self.protocol = protocol
        self.use_retries = use_retries
        self.max_num_retries = max_num_retries

        assert isinstance(num_seeds, int) and num_seeds >= 1, 'ERROR: num_seeds must be a positive integer'
        self.num_seeds = num_seeds
        if filename is None:
            self.filename = self.path_dat.stem
        else:
            self.filename = self._sanitize_filename(filename)

    @staticmethod
    def _sanitize_filename(filename: str) -> str:
        base_name = Path(filename).name

        sanitized = re.sub(r'[^a-zA-Z0-9_.-]', '_', base_name)
        sanitized = sanitized.strip('. ')

        if not sanitized:
            raise ValueError(f"Invalid filename provided: {filename!r}")

        return sanitized

    def set_replica_data(self, input_index, replica_index):
        self.input_index = input_index
        self.replica_index = replica_index


def create_mps_bash(
        simulation_inputs: list[SimulationInput],
        output_directory: str | Path,
        oxdna_executable_path: str | Path,
        num_parallel_simulations: int = 1,
        cuda_device: int = 0,
        rng_seed: int = 8,
):
    """ This is the main method of this package which creates the bash file that converts the SimulationInputs into
    the properly-configured directory structure for an mps-enabled oxDNA simulation on a single GPU.

    simulation_inputs: list[SimulationInput]: List of the input dat / top files + the simulation protocol parameters
        to use for creating the simulation directory files
    output_directory: str | Path: Directory where the bash and simulation files will be created
    oxdna_executable_path: str | Path: Path to the oxDNA executable (you must have previously installed oxDNA)
    num_parallel_simulations: int: Number of parallel simulations to run on the single GPU
    cuda_device: int: CUDA device to run the simulation on
    rng_seed: int: Master seed used to reproducibly allocate individual oxDNA seeds.
        Reproducing the allocation also requires the same input and stage order.
    """
    # First collect all the simulations
    generator = np.random.default_rng(rng_seed)
    expanded_inputs = _expand_simulation_inputs(simulation_inputs, generator)

    # Next, create the output folder structure for each of these simulations (and locally write their sim protocols)
    output = Path(output_directory).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for i in expanded_inputs:
        dir_name = f'{i.filename}_Replicate-{i.replica_index}'
        temp = output / dir_name
        temp.mkdir(parents=True, exist_ok=True)

        # Write protocol files
        original_dat, original_top = i.path_dat, i.path_top
        copy2(original_dat, temp / original_dat.name)
        copy2(original_top, temp / original_top.name)

        for stage_name, protocol in i.protocol.stages.items():
            if protocol.external_forces_file is not None:
                forces_file = protocol.external_forces_file
                forces_name = f'{stage_name}_{forces_file.name}'
                copy2(forces_file, temp / forces_name)
                protocol.external_forces_file = Path(forces_name)
            protocol.write(temp / f'{stage_name}.input')

    # Create individual bash files that accounts for 1) num_parallel_simulations and 2) enabling mps
    simulation_batches = [expanded_inputs[i:i + num_parallel_simulations] for i in range(0, len(expanded_inputs), num_parallel_simulations)]
    for batch in simulation_batches:
        pass

    # Finally, write the final top-level bash file that calls the individual bash scripts which properly segmented the
    # simulations into parallelized versions
    # DO NOT DO THIS YET
    print('f')

def _expand_simulation_inputs(simulation_inputs: list[SimulationInput], rng: np.random.Generator) -> list[SimulationInput]:
    """
    Expands the simulation inputs based on the specified number of independent RNG seeds. This will return a list of
    the total number of simulations that need to be distributed over the specified CUDA device.
    """
    all_inputs = []
    used_seeds = set()
    max_seed = 2**31 - 1

    for input_index, sim in enumerate(simulation_inputs, start=1):
        if not sim.protocol.stages:
            raise ValueError(f"Simulation input {sim.filename!r} has no protocol stages")
        for replica_index in range(1, sim.num_seeds + 1):
            replica = deepcopy(sim)
            replica.num_seeds = 1
            replica.set_replica_data(input_index, replica_index)

            input_dat = sim.path_dat.name
            input_top = sim.path_top.name

            for step, protocol in replica.protocol.stages.items():
                new_seed = int(rng.integers(1, max_seed + 1))
                while new_seed in used_seeds:
                    new_seed = int(rng.integers(1, max_seed + 1))
                used_seeds.add(new_seed)
                protocol.add_stage_data(
                    seed=new_seed,
                    dat=input_dat,
                    top=input_top,
                    lastconf = f"{step}_lastconf.dat"
                )
                input_dat = protocol.lastconf_file

            all_inputs.append(replica)

    return all_inputs
