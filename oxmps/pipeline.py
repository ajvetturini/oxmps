from copy import deepcopy
from pathlib import Path
import re
from shutil import copy2
from shlex import quote
from textwrap import dedent

import numpy as np

from .protocols import SimulationProtocol, MDProtocol, RelaxationProtocol

class SimulationInput:
    """ A simulation input simply connects an input oxDNA topology / dat file with a specified simulation protocol
    and also accounts for the number of independent seeds to run for that simulation. """
    def __init__(self,
                 path_dat: str | Path,
                 path_top: str | Path,
                 protocol: SimulationProtocol,
                 num_seeds: int = 1,
                 filename: str | None = None,
                 ):
        self.path_dat = Path(path_dat).resolve()
        self.path_top = Path(path_top).resolve()
        self.protocol = protocol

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
        use_retries: bool = False,
        max_num_retries: int = 3,  # Only used when use_retries == True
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

    Note that the use_retries / max_num_retries is used for the simulation-stage protocols. Sometimes, the MD simulation
    fails to start due to the nucleotide-to-nucleotide distance being subtly over an allowed threshold. A simple way
    to get around this is thru a quick (i.e., ~500K step) backbone-enforced relaxation (using the input of the
    post-relaxation stage configuration). Overall, this is probably specific to my system, but the relaxation gets to
    a quality state **most** of the time, with sparing (~1/40-50ish) where another quick relaxation was needed to get
    the state to pass the MD simulation checks. Obviously, if you have an exotic SimulationProtocol defined, then
    use_retries might not be as-useful (and moreso it helps me).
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
            if isinstance(protocol, MDProtocol) and protocol.observables_file is not None:
                observables_file = protocol.observables_file
                observables_name = f'{stage_name}_observables_{observables_file.name}'
                copy2(observables_file, temp / observables_name)
                protocol.observables_file = Path(observables_name)
            protocol.write(temp / f'{stage_name}.input')

    # Create individual bash files that accounts for 1) num_parallel_simulations and 2) enabling mps
    simulation_batches = [expanded_inputs[i:i + num_parallel_simulations] for i in range(0, len(expanded_inputs), num_parallel_simulations)]
    bash_names = []
    for i, batch in enumerate(simulation_batches):
        bash_names.append(_write_mps_batch(i, output, batch, oxdna_executable_path, cuda_device, use_retries,
                                           max_num_retries))

    # Finally, write the final top-level bash file that calls the individual bash scripts which properly segmented the
    # simulations into parallelized versions
    run_all = 'run_all_simulations.sh'
    run_all_path = output / run_all

    lines = ["#!/usr/bin/env bash"]
    for name in bash_names:
        lines.append(f'bash "{name}"')

    final_text = "\n".join(lines) + "\n"
    run_all_path.write_text(final_text, encoding="utf-8", newline="\n")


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

def _write_mps_batch(ct, output, batch, oxdna_path, cuda_device, use_retries, max_num_retries):
    """ Writes a bash file that runs the full pipeline of the designs belonging to the specified batch. This is placed
    onto the CUDA device specified. """

    if use_retries:
        bash_text = _get_retry_text(batch, oxdna_path, cuda_device, max_num_retries)
    else:
        bash_text = _get_no_retry_text(batch, oxdna_path, cuda_device)

    # Write this individual bash file out
    batch_name = f'mps_batch_{ct}.sh'
    batch_bash = output / batch_name
    batch_bash.write_text(bash_text, encoding="utf-8", newline="\n")

    return batch_name

def _get_retry_text(batch, oxdna_path, cuda_device, max_num_retries):
    """ This is the mps-enabled bash text for running the specified protocol WITH attempts for retries.
    Overall, this functionality is likely specific to my systems, but i have found that between relaxation
    and simulation there is a somewhat frequent occurence of failure due to a distance between nucleotide failure. To
    overcome this, I continue with a repeated relaxation of the most-recent relaxation configuration (up until
    max_num_retries). This repeat is a short relaxation (1e6 steps) but typically corrects the input to simulation.
    """
    if isinstance(max_num_retries, bool) or not isinstance(max_num_retries, int):
        raise TypeError("max_num_retries must be an integer")
    if max_num_retries < 0:
        raise ValueError("max_num_retries must be nonnegative")
    if max_num_retries == 0:
        return _get_no_retry_text(batch, oxdna_path, cuda_device)

    bash_text = dedent(r'''
            #!/usr/bin/env bash
            set -euo pipefail
            OXDNA_BIN=$(command -v __OXDNA_PATH__)
            [[ "$OXDNA_BIN" == /* ]] || OXDNA_BIN="$PWD/$OXDNA_BIN"
            command -v nvidia-cuda-mps-control >/dev/null
            cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
            export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
            export CUDA_VISIBLE_DEVICES=__CUDA_DEVICE__
            max_retries=__MAX_RETRIES__
            pids=()
            mps_started=0
            cleanup() {
                status=$?
                trap - EXIT INT TERM
                for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
                for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
                if (( mps_started )); then
                    printf 'quit\n' | nvidia-cuda-mps-control >/dev/null 2>&1 || true
                fi
                exit "$status"
            }
            trap cleanup EXIT
            trap 'exit 130' INT
            trap 'exit 143' TERM
            mps_root=$(mktemp -d /tmp/oxmps.XXXXXX)
            export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
            export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
            mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
            nvidia-cuda-mps-control -d
            mps_started=1
            ready=0
            for attempt in {1..50}; do
                if printf 'get_server_list\n' | nvidia-cuda-mps-control >/dev/null 2>&1; then
                    ready=1
                    break
                fi
                sleep 0.1
            done
            (( ready )) || { echo "MPS did not start; see $CUDA_MPS_LOG_DIRECTORY" >&2; exit 1; }
            unset CUDA_VISIBLE_DEVICES

            is_bond_distance_error() {
                grep -Eiq 'distance between bonded neighbo.*exceeds acceptable values' "$1" || {
                    grep -Eiq 'bonded|nucleotide|particle' "$1" && grep -Eiq 'too far apart' "$1"
                }
            }

            run_pipeline() {
                local directory=$1
                shift
                local child="" stage backend relaxation configuration seed status
                local attempts prefix recovery_conf retry_seed log
                local -a args
                cleanup_pipeline() {
                    if [[ -n "$child" ]]; then
                        kill -TERM "$child" 2>/dev/null || true
                        wait "$child" 2>/dev/null || true
                    fi
                }
                run_oxdna() {
                    local result
                    "$OXDNA_BIN" "$@" &
                    child=$!
                    if wait "$child"; then
                        child=""
                        return 0
                    else
                        result=$?
                        child=""
                        return "$result"
                    fi
                }
                trap cleanup_pipeline EXIT
                trap 'exit 130' INT
                trap 'exit 143' TERM
                cd -- "$directory"
                while (( $# )); do
                    stage=$1
                    backend=$2
                    relaxation=$3
                    configuration=$4
                    seed=$5
                    shift 5
                    attempts=0
                    log="${stage%.input}.log"
                    while :; do
                        args=("$stage")
                        if [[ "$backend" == CUDA ]]; then args+=(CUDA_device=0); fi
                        if (( attempts )); then args+=("conf_file=$configuration"); fi
                        printf 'Starting %s in %s (retry %s)\n' "$stage" "$PWD" "$attempts"
                        if run_oxdna "${args[@]}" > "$log" 2>&1; then
                            break
                        else
                            status=$?
                        fi
                        if [[ -z "$relaxation" ]] || ! is_bond_distance_error "$log" ||
                                grep -Eiq '(^|[[:space:]])RELEASE:|during the simulation' "$log"; then
                            printf '%s failed (exit %s); see %s/%s\n' "$stage" "$status" "$PWD" "$log" >&2
                            exit "$status"
                        fi
                        if (( attempts >= max_retries )); then
                            printf '%s failed to initialize after %s relaxation retries; see %s/%s\n' \
                                "$stage" "$attempts" "$PWD" "$log" >&2
                            exit "$status"
                        fi
                        attempts=$((attempts + 1))
                        prefix="${stage%.input}_retry_${attempts}"
                        recovery_conf="${prefix}_lastconf.dat"
                        retry_seed=$(( (seed - 1 + attempts) % 2147483647 + 1 ))
                        printf 'Relaxation retry %s/%s for %s from %s\n' \
                            "$attempts" "$max_retries" "$stage" "$configuration"
                        if run_oxdna "$relaxation" CUDA_device=0 steps=1000000 \
                                "conf_file=$configuration" "lastconf_file=$recovery_conf" \
                                "trajectory_file=${prefix}_trajectory.dat" "energy_file=${prefix}_energy.dat" \
                                "seed=$retry_seed" external_forces=false restart_step_counter=true \
                                > "${prefix}.log" 2>&1; then
                            if [[ ! -s "$recovery_conf" ]] ||
                                    grep -Eiq '(^|[[:space:]=])[-+]?(nan|inf(inity)?)([[:space:]]|$)' "$recovery_conf"; then
                                printf 'Invalid relaxation output for %s; see %s/%s.log\n' \
                                    "$stage" "$PWD" "$prefix" >&2
                                exit 1
                            fi
                            configuration=$recovery_conf
                        else
                            status=$?
                            printf 'Relaxation retry failed (exit %s); see %s/%s.log\n' \
                                "$status" "$PWD" "$prefix" >&2
                            exit "$status"
                        fi
                    done
                done
                exit 0
            }
            ''').lstrip('\n')
    bash_text = bash_text.replace('__OXDNA_PATH__', quote(Path(oxdna_path).as_posix()))
    bash_text = bash_text.replace('__CUDA_DEVICE__', quote(str(cuda_device)))
    bash_text = bash_text.replace('__MAX_RETRIES__', str(max_num_retries))

    for simulation in batch:
        arguments = [f'{simulation.filename}_Replicate-{simulation.replica_index}']
        relaxation = ''
        for stage_name, protocol in simulation.protocol.stages.items():
            if isinstance(protocol, RelaxationProtocol):
                relaxation = f'{stage_name}.input'
            retry_input = relaxation if isinstance(protocol, MDProtocol) else ''
            arguments.extend((f'{stage_name}.input', protocol.backend, retry_input,
                              Path(protocol.conf_file).as_posix(), str(protocol.seed)))
        bash_text += 'run_pipeline ' + ' '.join(quote(argument) for argument in arguments) + ' &\n'
        bash_text += 'pids+=("$!")\n'

    bash_text += dedent(r'''
            failed=0
            for index in "${!pids[@]}"; do
                if ! wait "${pids[$index]}"; then failed=1; fi
                unset 'pids[index]'
            done
            exit "$failed"
            ''')
    return bash_text


def _get_no_retry_text(batch, oxdna_path, cuda_device):
    """ This is the mps-enabled bash text for running the specified protocol WITHOUT any attempt for retries.
    Overall, that thread of the parallelized batch will end (due to the simulation failure) while the others continue.
    """
    bash_text = dedent(r'''
            #!/usr/bin/env bash
            set -euo pipefail
            OXDNA_BIN=$(command -v __OXDNA_PATH__)
            [[ "$OXDNA_BIN" == /* ]] || OXDNA_BIN="$PWD/$OXDNA_BIN"
            command -v nvidia-cuda-mps-control >/dev/null
            cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
            export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
            export CUDA_VISIBLE_DEVICES=__CUDA_DEVICE__
            pids=()
            mps_started=0
            cleanup() {
                status=$?
                trap - EXIT INT TERM
                for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
                for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
                if (( mps_started )); then
                    printf 'quit\n' | nvidia-cuda-mps-control >/dev/null 2>&1 || true
                fi
                exit "$status"
            }
            trap cleanup EXIT
            trap 'exit 130' INT
            trap 'exit 143' TERM
            mps_root=$(mktemp -d /tmp/oxmps.XXXXXX)
            export CUDA_MPS_PIPE_DIRECTORY="$mps_root/pipe"
            export CUDA_MPS_LOG_DIRECTORY="$mps_root/log"
            mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
            nvidia-cuda-mps-control -d
            mps_started=1
            ready=0
            for attempt in {1..50}; do
                if printf 'get_server_list\n' | nvidia-cuda-mps-control >/dev/null 2>&1; then
                    ready=1
                    break
                fi
                sleep 0.1
            done
            (( ready )) || { echo "MPS did not start; see $CUDA_MPS_LOG_DIRECTORY" >&2; exit 1; }
            unset CUDA_VISIBLE_DEVICES

            run_pipeline() {
                local directory=$1
                shift
                local child="" stage backend status
                local -a args
                cleanup_pipeline() {
                    if [[ -n "$child" ]]; then
                        kill -TERM "$child" 2>/dev/null || true
                        wait "$child" 2>/dev/null || true
                    fi
                }
                trap cleanup_pipeline EXIT
                trap 'exit 130' INT
                trap 'exit 143' TERM
                cd -- "$directory"
                while (( $# )); do
                    stage=$1
                    backend=$2
                    shift 2
                    args=("$stage")
                    if [[ "$backend" == CUDA ]]; then args+=(CUDA_device=0); fi
                    printf 'Starting %s in %s\n' "$stage" "$PWD"
                    "$OXDNA_BIN" "${args[@]}" > "${stage%.input}.log" 2>&1 &
                    child=$!
                    if wait "$child"; then
                        child=""
                    else
                        status=$?
                        child=""
                        printf '%s failed (exit %s); see %s/%s.log\n' "$stage" "$status" "$PWD" "${stage%.input}" >&2
                        exit "$status"
                    fi
                done
                exit 0
            }
            ''').lstrip('\n')
    bash_text = bash_text.replace('__OXDNA_PATH__', quote(Path(oxdna_path).as_posix()))
    bash_text = bash_text.replace('__CUDA_DEVICE__', quote(str(cuda_device)))

    for simulation in batch:
        arguments = [f'{simulation.filename}_Replicate-{simulation.replica_index}']
        for stage_name, protocol in simulation.protocol.stages.items():
            arguments.extend((f'{stage_name}.input', protocol.backend))
        bash_text += 'run_pipeline ' + ' '.join(quote(argument) for argument in arguments) + ' &\n'
        bash_text += 'pids+=("$!")\n'

    bash_text += dedent(r'''
            failed=0
            for index in "${!pids[@]}"; do
                if ! wait "${pids[$index]}"; then failed=1; fi
                unset 'pids[index]'
            done
            exit "$failed"
            ''')

    return bash_text
