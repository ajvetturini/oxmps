from pathlib import Path
import re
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
    """
    # First collect all the simulations
    generator = np.random.default_rng(rng_seed)
    expanded_inputs = _expand_simulation_inputs(simulation_inputs, generator)
    pass

def _expand_simulation_inputs(simulation_inputs: list[SimulationInput], rng: np.random.Generator):
    """ Expands the simulation inputs based on the RNG seed (and generates / assigns RNG seeds here) """
    all_inputs = []

    for sim in simulation_inputs:
        for _ in range(sim.num_seeds):
            for step, protocol in sim.protocol.stages.items():
                new_seed = None  # Generate new RNG seed

                if '1' in step:
                    input_dat = sim.path_dat
                    input_top = sim.path_top
                else:
                    # After the first step (i.e., likely a minimize), we need to use lastconf_file used by the
                    protocol
                    pass

                protocol.add_sim_data(
                    seed=new_seed,
                    input_dat=sim.path_dat,
                    input_top=sim.path_top,
                )
