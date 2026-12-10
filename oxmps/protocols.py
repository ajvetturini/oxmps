import math
from pathlib import Path
import re
from typing import Literal


class SimulationProtocol:
    def __init__(self, name: str) -> None:
        self.name = name
        self.stages = {}
        self._ct = 1

    def _add(self, protocol: "ProtocolStage", sim_type: str) -> None:
        """ Adds a protocol to the simulation pipeline """
        name = f'{self._ct}_{sim_type}'
        self.stages[name] = protocol
        self._ct += 1

    def add_minimization(
            self,
            sim_name: str = 'minimize',
            *,
            steps: int = 1_000,
            dt: float = 0.005,
            minimization_max_step: float = 0.005,
            max_backbone_force: float = 5.0,
            max_backbone_force_far: float = 10.0,
            refresh_vel: bool = True,
            print_conf_interval: int = 100,
            print_energy_every: int = 10,
            temperature: float | str = "20C",
            interaction_type: str = "DNA2",
            salt_concentration: float = 1.0,
            use_average_seq: bool = True,
            seq_dep_file: str | Path | None = None,
            restart_step_counter: bool = True,
            time_scale: Literal["linear", "log_lin"] = "linear",
            print_conf_ppc: int | None = None,
            verlet_skin: float = 0.2,
            external_forces_file: str | Path | None = None,
    ) -> None:
        self._add(MinimizationProtocol(
            steps=steps,
            dt=dt,
            minimization_max_step=minimization_max_step,
            max_backbone_force=max_backbone_force,
            max_backbone_force_far=max_backbone_force_far,
            refresh_vel=refresh_vel,
            print_conf_interval=print_conf_interval,
            print_energy_every=print_energy_every,
            temperature=temperature,
            interaction_type=interaction_type,
            salt_concentration=salt_concentration,
            use_average_seq=use_average_seq,
            seq_dep_file=seq_dep_file,
            restart_step_counter=restart_step_counter,
            time_scale=time_scale,
            print_conf_ppc=print_conf_ppc,
            verlet_skin=verlet_skin,
            external_forces_file=external_forces_file,
        ), sim_name)

    def add_relaxation(
            self,
            sim_name: str = 'relax',
            *,
            steps: int = 2_000_000,
            dt: float = 0.002,
            diff_coeff: float = 2.5,
            newtonian_steps: int = 1,
            max_backbone_force: float = 5.0,
            max_backbone_force_far: float = 10.0,
            max_density_multiplier: float = 2.0,
            refresh_vel: bool = True,
            print_conf_interval: int = 100_000,
            print_energy_every: int = 10_000,
            temperature: float | str = "20C",
            interaction_type: str = "DNA2",
            salt_concentration: float = 1.0,
            use_average_seq: bool = True,
            seq_dep_file: str | Path | None = None,
            restart_step_counter: bool = True,
            time_scale: Literal["linear", "log_lin"] = "linear",
            print_conf_ppc: int | None = None,
            verlet_skin: float = 0.2,
            external_forces_file: str | Path | None = None,
    ) -> None:
        self._add(RelaxationProtocol(
            steps=steps,
            dt=dt,
            diff_coeff=diff_coeff,
            newtonian_steps=newtonian_steps,
            max_backbone_force=max_backbone_force,
            max_backbone_force_far=max_backbone_force_far,
            max_density_multiplier=max_density_multiplier,
            refresh_vel=refresh_vel,
            print_conf_interval=print_conf_interval,
            print_energy_every=print_energy_every,
            temperature=temperature,
            interaction_type=interaction_type,
            salt_concentration=salt_concentration,
            use_average_seq=use_average_seq,
            seq_dep_file=seq_dep_file,
            restart_step_counter=restart_step_counter,
            time_scale=time_scale,
            print_conf_ppc=print_conf_ppc,
            verlet_skin=verlet_skin,
            external_forces_file=external_forces_file,
        ), sim_name)

    def add_simulation(
            self,
            sim_name: str = 'simulation',
            *,
            steps: int = 10_000_000,
            dt: float = 0.005,
            diff_coeff: float = 0.5,
            newtonian_steps: int = 53,
            max_density_multiplier: float = 2.0,
            refresh_vel: bool = False,
            print_conf_interval: int = 100_000,
            print_energy_every: int = 10_000,
            observables_file: str | Path | None = None,
            temperature: float | str = "20C",
            interaction_type: str = "DNA2",
            salt_concentration: float = 1.0,
            use_average_seq: bool = True,
            seq_dep_file: str | Path | None = None,
            restart_step_counter: bool = True,
            time_scale: Literal["linear", "log_lin"] = "linear",
            print_conf_ppc: int | None = None,
            verlet_skin: float = 0.2,
            external_forces_file: str | Path | None = None,
    ) -> None:
        self._add(MDProtocol(
            steps=steps,
            dt=dt,
            diff_coeff=diff_coeff,
            newtonian_steps=newtonian_steps,
            max_density_multiplier=max_density_multiplier,
            refresh_vel=refresh_vel,
            print_conf_interval=print_conf_interval,
            print_energy_every=print_energy_every,
            observables_file=observables_file,
            temperature=temperature,
            interaction_type=interaction_type,
            salt_concentration=salt_concentration,
            use_average_seq=use_average_seq,
            seq_dep_file=seq_dep_file,
            restart_step_counter=restart_step_counter,
            time_scale=time_scale,
            print_conf_ppc=print_conf_ppc,
            verlet_skin=verlet_skin,
            external_forces_file=external_forces_file,
        ), sim_name)


class ProtocolStage:
    """
    These are the common stage inputs for minimization, relaxation, or MD protocols to keep information properly
    segmented. Temperature can accept simulation units, kelvin, or celsius. Salt concentration is in molar and is
    only used by models like DNA2 or DNA3.

    I have pre-selected the starting choices below, but they are by no means a universal default. I have selected to
    use the DNA2 model at 20C with 1 M salt and a fresh step counter (i.e., not continuing simulations).

    Reference:
    https://github.com/lorenzo-rovigatti/oxDNA/blob/master/input_options.md
    https://lorenzo-rovigatti.github.io/oxDNA/input.html
    """

    def __init__(
            self,
            *,
            steps: int,
            temperature: float | str = "20C",
            interaction_type: str = "DNA2",
            salt_concentration: float = 1.0,
            use_average_seq: bool = True,
            seq_dep_file: str | Path | None = None,
            restart_step_counter: bool = True,
            time_scale: Literal["linear", "log_lin"] = "linear",
            print_conf_interval: int = 100_000,
            print_conf_ppc: int | None = None,
            print_energy_every: int = 1_000,
            verlet_skin: float = 0.2,
            external_forces_file: str | Path | None = None,
            max_io: float = 10.0  # NOTE: This is 1.0 by default, but that caused me issues.
    ) -> None:
        for name, value in (
                ("steps", steps),
                ("print_conf_interval", print_conf_interval),
                ("print_energy_every", print_energy_every),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an integer")
            minimum = 0 if name == "print_energy_every" else 1
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")

        for name, value in (
                ("salt_concentration", salt_concentration),
                ("verlet_skin", verlet_skin),
                ("max_io", max_io),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        for name, value in (
                ("use_average_seq", use_average_seq),
                ("restart_step_counter", restart_step_counter),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a boolean")

        self._validate_temperature(temperature)

        if not isinstance(interaction_type, str):
            raise TypeError("interaction_type must be a string")

        if re.fullmatch(r"[A-Za-z0-9_]+", interaction_type) is None:
            raise ValueError("interaction_type must be a nonempty model name")

        if not isinstance(time_scale, str):
            raise TypeError("time_scale must be a string")

        if time_scale not in ("linear", "log_lin"):
            raise ValueError("time_scale must be 'linear' or 'log_lin'")

        if print_conf_ppc is not None:
            if isinstance(print_conf_ppc, bool) or not isinstance(print_conf_ppc, int):
                raise TypeError("print_conf_ppc must be an integer")
            if print_conf_ppc <= 0:
                raise ValueError("print_conf_ppc must be positive")

        if time_scale == "log_lin" and print_conf_ppc is None:
            raise ValueError("print_conf_ppc is required when time_scale='log_lin'")

        seq_dep_file = self._validate_path("seq_dep_file", seq_dep_file)
        external_forces_file = self._validate_path("external_forces_file", external_forces_file)
        if not use_average_seq and seq_dep_file is None:
            raise ValueError("seq_dep_file is required when use_average_seq=False")

        self.steps = steps
        self.temperature = temperature
        self.interaction_type = interaction_type
        self.salt_concentration = salt_concentration
        self.use_average_seq = use_average_seq
        self.seq_dep_file = seq_dep_file
        self.restart_step_counter = restart_step_counter
        self.time_scale = time_scale
        self.print_conf_interval = print_conf_interval
        self.print_conf_ppc = print_conf_ppc
        self.print_energy_every = print_energy_every
        self.verlet_skin = verlet_skin
        self.external_forces_file = external_forces_file
        self.max_io = max_io

    @staticmethod
    def _validate_temperature(temperature: float | str) -> None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float, str)):
            raise TypeError("temperature must be a number or an oxDNA temperature string")

        match = re.fullmatch(
            r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*([cCkK]?)",
            str(temperature).strip(),
        )
        if match is None:
            raise ValueError("temperature must use simulation units, kelvin (e.g. '300K'), or celsius (e.g. '20C')")

        value = float(match.group(1))
        minimum = -273.15 if match.group(2).lower() == "c" else 0
        if not math.isfinite(value) or value <= minimum:
            raise ValueError("temperature must be finite and above absolute zero")

    @staticmethod
    def _validate_path(name: str, value: str | Path | None) -> Path | None:
        if value is None:
            return None
        if not isinstance(value, (str, Path)):
            raise TypeError(f"{name} must be a string or Path")
        if isinstance(value, str) and not value.strip():
            raise ValueError(f"{name} must not be empty")
        return Path(value)

    def add_stage_data(self, seed: int, dat: str | Path, top: str | Path, lastconf: str | Path) -> None:
        """ This is the data that is simulation-specific and is added in when the mps_bash file is written """
        self.seed = seed
        self.conf_file = dat
        self.topology = top
        self.lastconf_file = lastconf

    def write(self, path: str | Path) -> Path:
        """ Write this stage's oxDNA input, with output filenames based on the input filename """
        required = ("seed", "conf_file", "topology", "lastconf_file")
        if any(not hasattr(self, name) for name in required):
            raise ValueError("Call add_stage_data before writing a protocol stage")

        path = Path(path)
        options = vars(self).copy()
        options["T"] = options.pop("temperature")
        options["trajectory_file"] = f"{path.stem}_trajectory.dat"
        options["energy_file"] = f"{path.stem}_energy.dat"
        options["external_forces"] = self.external_forces_file is not None
        if self.external_forces_file is not None and self.external_forces_file.suffix.lower() == ".json":
            options["external_forces_as_JSON"] = True

        lines = []
        for name, value in options.items():
            if value is None:
                continue
            if isinstance(value, bool):
                value = str(value).lower()
            elif isinstance(value, Path):
                value = value.as_posix()
            lines.append(f"{name} = {value}")

        path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        return path


class MinimizationProtocol(ProtocolStage):
    """
    Settings for oxDNA's CPU minimizer (sim_type = min) that is a typical first-pass over an input origami design file.

    The default options used are 1,000 steps with backbone-force settings of 5 and 10 in reduced units, trajectory
     output every 100 steps, and energy output every 10 steps. Overall, unless you are working with heavily strained
     or awkward designs, you will likely not need much minimization.

    Some minimization-specific options are
    - minimization_max_step which bounds the translation and rotation per iteration
    - dt is required by oxDNA's inherited MD input parser, but does not control the minimization displacement
    - refresh_vel=True allows initialization from configurations with zero angular momenta
    """

    def __init__(
            self,
            *,
            steps: int = 1_000,
            dt: float = 0.005,
            minimization_max_step: float = 0.005,
            max_backbone_force: float = 5.0,
            max_backbone_force_far: float = 10.0,
            refresh_vel: bool = True,
            print_conf_interval: int = 100,
            print_energy_every: int = 10,
            temperature: float | str = "20C",
            interaction_type: str = "DNA2",
            salt_concentration: float = 1.0,
            use_average_seq: bool = True,
            seq_dep_file: str | Path | None = None,
            restart_step_counter: bool = True,
            time_scale: Literal["linear", "log_lin"] = "linear",
            print_conf_ppc: int | None = None,
            verlet_skin: float = 0.2,
            external_forces_file: str | Path | None = None,
            max_io: float = 10.0,
    ) -> None:
        for name, value in (
                ("dt", dt),
                ("minimization_max_step", minimization_max_step),
                ("max_backbone_force", max_backbone_force),
                ("max_backbone_force_far", max_backbone_force_far),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        if not isinstance(refresh_vel, bool):
            raise TypeError("refresh_vel must be a boolean")

        super().__init__(
            steps=steps,
            temperature=temperature,
            interaction_type=interaction_type,
            salt_concentration=salt_concentration,
            use_average_seq=use_average_seq,
            seq_dep_file=seq_dep_file,
            restart_step_counter=restart_step_counter,
            time_scale=time_scale,
            print_conf_interval=print_conf_interval,
            print_conf_ppc=print_conf_ppc,
            print_energy_every=print_energy_every,
            verlet_skin=verlet_skin,
            external_forces_file=external_forces_file,
            max_io=max_io,
        )

        self.backend = "CPU"
        self.sim_type = "min"
        self.dt = dt
        self.minimization_max_step = minimization_max_step
        self.max_backbone_force = max_backbone_force
        self.max_backbone_force_far = max_backbone_force_far
        self.refresh_vel = refresh_vel

class RelaxationProtocol(ProtocolStage):
    """
    Settings for backbone-limited MD relaxation on CUDA that typically comes after a minimization

    The defaults are 2,000,000 steps with dt=0.002, the Langevin thermostat, diff_coeff=2.5, newtonian_steps=1,
    and backbone-force settings of 5 and 10 in reduced units. Trajectory output occurs every 100,000 steps and
    energy output every 10,000 steps.

    The backbone-force parameters modify the bonded potential and do not require an external force file. An optional
    external_forces_file can supply additional forces (e.g. mutual trap forces for heavily-strained configs). Another
    optional feature is the max_density_multiplier which allocates more memory to the data structures used to manage
    cell lists on CUDA. It may be necessary to increase this number in large boxes / those with large local densities
    of nucleotides.

    CUDA particle sorting is disabled when an external forces file is supplied, since oxDNA does not support that
    combination. I have fixed CUDA to use mixed precision, Verlet lists, and edge-based forces. Note that the CUDA
    device is not supplied here as that is established during the bash-writing process
    """

    def __init__(
            self,
            *,
            steps: int = 2_000_000,
            dt: float = 0.002,
            diff_coeff: float = 2.5,
            newtonian_steps: int = 1,
            max_backbone_force: float = 5.0,
            max_backbone_force_far: float = 10.0,
            max_density_multiplier: float = 2.0,
            refresh_vel: bool = True,
            print_conf_interval: int = 100_000,
            print_energy_every: int = 10_000,
            temperature: float | str = "20C",
            interaction_type: str = "DNA2",
            salt_concentration: float = 1.0,
            use_average_seq: bool = True,
            seq_dep_file: str | Path | None = None,
            restart_step_counter: bool = True,
            time_scale: Literal["linear", "log_lin"] = "linear",
            print_conf_ppc: int | None = None,
            verlet_skin: float = 0.2,
            external_forces_file: str | Path | None = None,
            max_io: float = 10.0
    ) -> None:
        for name, value in (
                ("dt", dt),
                ("diff_coeff", diff_coeff),
                ("max_backbone_force", max_backbone_force),
                ("max_backbone_force_far", max_backbone_force_far),
                ("max_density_multiplier", max_density_multiplier),
                ("max_io", max_io)
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        if isinstance(newtonian_steps, bool) or not isinstance(newtonian_steps, int):
            raise TypeError("newtonian_steps must be an integer")
        if newtonian_steps <= 0:
            raise ValueError("newtonian_steps must be positive")
        if not isinstance(refresh_vel, bool):
            raise TypeError("refresh_vel must be a boolean")

        super().__init__(
            steps=steps,
            temperature=temperature,
            interaction_type=interaction_type,
            salt_concentration=salt_concentration,
            use_average_seq=use_average_seq,
            seq_dep_file=seq_dep_file,
            restart_step_counter=restart_step_counter,
            time_scale=time_scale,
            print_conf_interval=print_conf_interval,
            print_conf_ppc=print_conf_ppc,
            print_energy_every=print_energy_every,
            verlet_skin=verlet_skin,
            external_forces_file=external_forces_file,
            max_io=max_io,
        )

        self.backend = "CUDA"
        self.sim_type = "MD"
        self.thermostat = "langevin"
        self.trajectory_print_momenta = False
        self.dt = dt
        self.diff_coeff = diff_coeff
        self.newtonian_steps = newtonian_steps
        self.max_backbone_force = max_backbone_force
        self.max_backbone_force_far = max_backbone_force_far
        self.max_density_multiplier = max_density_multiplier
        self.refresh_vel = refresh_vel
        self.backend_precision = "mixed"
        self.CUDA_list = "verlet"
        self.CUDA_sort_every = 0 if self.external_forces_file is not None else 10_000
        self.use_edge = True
        self.edge_n_forces = 1
        self.cells_auto_optimisation = True

class MDProtocol(ProtocolStage):
    """
    Settings for production MD on CUDA with the full backbone potential

    Defaults here are 1e7 (10,000,000) steps with dt=0.005, the Brownian thermostat, diff_coeff=0.5, and
    newtonian_steps=53. Trajectory output occurs every 100,000 steps and energy output every 10,000 steps.

    Another potentially relevant feature is the max_density_multiplier which allocates more memory to the data structures
    used to manage cell lists on CUDA. It may be necessary to increase this number in large boxes / those with large
    local densities of nucleotides.

    CUDA particle sorting is disabled when an external forces file is supplied, since oxDNA does not support that
    combination. I have fixed CUDA to use mixed precision, Verlet lists, and edge-based forces. Note that the CUDA
    device is not supplied here as that is established during the bash-writing process
    """

    def __init__(
            self,
            *,
            steps: int = 10_000_000,
            dt: float = 0.005,
            diff_coeff: float = 0.5,
            newtonian_steps: int = 53,
            max_density_multiplier: float = 2.0,
            refresh_vel: bool = False,
            print_conf_interval: int = 100_000,
            print_energy_every: int = 10_000,
            observables_file: str | Path | None = None,
            temperature: float | str = "20C",
            interaction_type: str = "DNA2",
            salt_concentration: float = 1.0,
            use_average_seq: bool = True,
            seq_dep_file: str | Path | None = None,
            restart_step_counter: bool = True,
            time_scale: Literal["linear", "log_lin"] = "linear",
            print_conf_ppc: int | None = None,
            verlet_skin: float = 0.2,
            external_forces_file: str | Path | None = None,
            max_io: float = 10.0
    ) -> None:
        for name, value in (
                ("dt", dt),
                ("diff_coeff", diff_coeff),
                ("max_density_multiplier", max_density_multiplier),
                ("max_io", max_io),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

        if isinstance(newtonian_steps, bool) or not isinstance(newtonian_steps, int):
            raise TypeError("newtonian_steps must be an integer")
        if newtonian_steps <= 0:
            raise ValueError("newtonian_steps must be positive")
        if not isinstance(refresh_vel, bool):
            raise TypeError("refresh_vel must be a boolean")

        super().__init__(
            steps=steps,
            temperature=temperature,
            interaction_type=interaction_type,
            salt_concentration=salt_concentration,
            use_average_seq=use_average_seq,
            seq_dep_file=seq_dep_file,
            restart_step_counter=restart_step_counter,
            time_scale=time_scale,
            print_conf_interval=print_conf_interval,
            print_conf_ppc=print_conf_ppc,
            print_energy_every=print_energy_every,
            verlet_skin=verlet_skin,
            external_forces_file=external_forces_file,
            max_io=max_io,
        )

        self.backend = "CUDA"
        self.sim_type = "MD"
        self.thermostat = "brownian"
        self.trajectory_print_momenta  = False
        self.dt = dt
        self.diff_coeff = diff_coeff
        self.newtonian_steps = newtonian_steps
        self.max_density_multiplier = max_density_multiplier
        self.refresh_vel = refresh_vel
        self.observables_file = self._validate_path("observables_file", observables_file)
        self.backend_precision = "mixed"
        self.CUDA_list = "verlet"
        self.CUDA_sort_every = 0 if self.external_forces_file is not None else 10_000
        self.use_edge = True
        self.edge_n_forces = 1
        self.cells_auto_optimisation = True
