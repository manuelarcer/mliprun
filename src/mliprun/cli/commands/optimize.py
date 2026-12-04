import contextlib
import csv
import sys
import time
import traceback
import typer
from pathlib import Path
from ase.io import read
from typer.core import TyperCommand
from mliprun.core.optimize import (
    run_optimization, OPTIMIZER_MAP, resolve_cell_mode)
from mliprun.core.run_record import BatchInfo, RunContext, new_batch_id
from mliprun.core.committee.calculator import CommitteeError
from mliprun.core.committee.config import CommitteeConfigError, load_committee
from mliprun.core.committee.remote import DEFAULT_CALC_TIMEOUT_S
from mliprun.cli.committee_session import (
    reject_conflicting_options,
    report_committee_uncertainty,
    started_committee,
)
from mliprun.cli.utils import (
    AQCAT_FIDELITY_HELP,
    AQCAT_SPIN_HELP,
    DEVICE_HELP,
    MACE_HEAD_HELP,
    MLIP_HELP,
    PLOT_HELP,
    UMA_TASK_HELP,
    _resolve_device,
    build_calculator,
    check_aqcat_optimize,
    detect_mlip,
    echo_aqcat_settings,
    is_aqcat_tag,
    param_sources_from_ctx,
    resolve_aqcat_fidelity,
    setup_calculator,
    validate_mlip,
    SEVENNET_TASK_HELP,
)

app = typer.Typer(help="Run geometry optimization on structures.")


def _find_input_structure(subdir: Path, pattern: str) -> Path:
    """Return the single input structure in ``subdir`` matching ``pattern``.

    The platform's own optimization outputs (``*_final.vasp``) are excluded so
    a batch can be safely re-run or resumed without the output being mistaken
    for a fresh input. Raises ``ValueError`` if zero or more than one candidate
    remains.
    """
    candidates = [
        p for p in sorted(subdir.glob(pattern))
        if p.is_file() and not p.name.endswith("_final.vasp")
    ]
    if not candidates:
        raise ValueError(f"no input structure matching '{pattern}'")
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise ValueError(
            f"multiple structures match '{pattern}' ({names}); "
            f"narrow --input-name to pick one"
        )
    return candidates[0]


RELAX_CELL_HELP = (
    "Relax the simulation cell as well as the positions. Takes what to "
    "relax: 'all' (volume and shape, VASP ISIF=3-equivalent), 'volume' "
    "(shape fixed, like ISIF=8) or 'shape' (volume fixed, like ISIF=4). "
    "A bare --relax-cell means 'all'. Wraps atoms in ASE's FrechetCellFilter "
    "(or ExpCellFilter on older ASE).")


def fill_bare_relax_cell(args: list) -> list:
    """Give a bare ``--relax-cell`` its value ``all``.

    Typer cannot declare one option that is both a flag and takes a value, and
    every existing job script uses the bare flag. So before parsing, a
    ``--relax-cell`` followed by nothing, or by another option, becomes
    ``--relax-cell all``.
    """
    filled = []
    for index, token in enumerate(args):
        filled.append(token)
        if token == "--relax-cell":
            following = args[index + 1] if index + 1 < len(args) else None
            if following is None or following.startswith("-"):
                filled.append("all")
    return filled


class _RelaxCellCommand(TyperCommand):
    """A command that accepts ``--relax-cell`` with or without a value."""

    def parse_args(self, ctx, args):
        return super().parse_args(ctx, fill_bare_relax_cell(list(args)))


def _resolve_cell_mode_or_exit(relax_cell):
    """Resolved cell mode, or exit 1 before anything loads on a bad value."""
    try:
        return resolve_cell_mode(relax_cell, name="--relax-cell")
    except ValueError as exc:
        typer.echo(f"❌ {exc}")
        raise typer.Exit(1)


def _refuse_aqcat_limits(mlip, optimizer, relax_cell) -> None:
    """Stop before any model loads if the AQCat model cannot do this run."""
    try:
        check_aqcat_optimize(mlip, optimizer, relax_cell)
    except ValueError as exc:
        typer.echo(f"❌ {exc}")
        raise typer.Exit(1)


@app.command(cls=_RelaxCellCommand)
def run(
    ctx: typer.Context,
    structure: Path = typer.Option(..., prompt=True, help="Structure file (.vasp)"),
    mlip: str = typer.Option("auto", help=MLIP_HELP),
    uma_task: str = typer.Option(None, help=UMA_TASK_HELP),
    device: str = typer.Option("auto", help=DEVICE_HELP),
    mace_head: str = typer.Option(None, help=MACE_HEAD_HELP),
    sevennet_task: str = typer.Option(None, help=SEVENNET_TASK_HELP),
    committee: Path = typer.Option(
        None, "--committee",
        help="Path to a committee.yaml declaring two or more MLIP members, "
             "each in its own env. Drives the relaxation with their mean "
             "force and reports their disagreement as a per-configuration "
             "uncertainty. Mutually exclusive with --mlip and the head/task "
             "options: the file owns model selection."),
    member_timeout: float = typer.Option(
        DEFAULT_CALC_TIMEOUT_S, "--member-timeout",
        help="Seconds a single committee member may take per single-point "
             "before it is killed and the run aborts. Model loading has its "
             "own, much longer budget."),
    uncertainty_threshold: float = typer.Option(
        None, "--uncertainty-threshold",
        help="Flag the final configuration when the committee's per-atom "
             "force disagreement over the free atoms exceeds this (eV/Å). "
             "NO DEFAULT: without it the run reports sigma_max_free and its "
             "ratio to fmax but asserts no "
             "verdict. There is no calibrated value yet -- same-level "
             "committees disagree by ~0.1 eV/Å. See docs/OUTPUTS.md."),
    optimizer: str = typer.Option("bfgs", help=f"Optimizer algorithm: {', '.join(OPTIMIZER_MAP.keys())}"),
    fmax: float = typer.Option(0.05, help="Force convergence threshold (eV/Å)"),
    max_steps: int = typer.Option(200, help="Maximum optimization steps"),
    relax_cell: str = typer.Option(
        None, "--relax-cell", metavar="[all|volume|shape]",
        help=RELAX_CELL_HELP),
    trajectory: str = typer.Option("opt.traj", help="Trajectory filename"),
    logfile: str = typer.Option("opt.log", help="Log filename"),
    verbose: bool = typer.Option(True, help="Show optimization progress table (forces, energies)"),
    plot: bool = typer.Option(False, "--plot/--no-plot", help=PLOT_HELP),
    uncertainty_plot: bool = typer.Option(
        False, "--uncertainty-plot/--no-uncertainty-plot",
        help="Write <name>_uncertainty.png: committee mean energy with its "
             "spread band on the primary y-axis, max force with its "
             "sigma_max_free band on the secondary, against the fmax target. "
             "Requires --committee. Independent of --plot."),
    aqcat_spin: str = typer.Option(None, help=AQCAT_SPIN_HELP),
    aqcat_fidelity: str = typer.Option(None, help=AQCAT_FIDELITY_HELP),
):
    """
    Run geometry optimization using a supported MLIP model.

    Optimizes atomic positions to minimize forces until fmax convergence is reached.
    """
    resolved_mode = _resolve_cell_mode_or_exit(relax_cell)

    # Read structure
    atoms = read(structure)
    typer.echo(f"📂 Loaded structure: {structure.name}")
    typer.echo(f"   Atoms: {len(atoms)}, Formula: {atoms.get_chemical_formula()}")

    committee_config = None
    committee_calc = None
    if committee is not None:
        reject_conflicting_options(ctx)
        try:
            committee_config = load_committee(committee)
        except CommitteeConfigError as exc:
            typer.echo(f"❌ {exc}")
            raise typer.Exit(1)
        mlip = "committee"
        typer.echo(f"🧠 Committee of {len(committee_config.members)} members "
                   f"from {committee}")
        for spec in committee_config.members:
            typer.echo(f"   {spec.name}: {spec.mlip} "
                       f"[{spec.level_of_theory}] gpu={spec.gpu} "
                       f"env={spec.env}")
        if committee_config.mixed_theory:
            typer.echo(f"\n⚠️  {committee_config.mixed_theory_warning()}\n")
    else:
        # Detect or validate MLIP
        if mlip == "auto":
            mlip = detect_mlip()
            typer.echo(f"🧠 Auto-detected MLIP: {mlip}")
            # An auto-detected tag still has to satisfy its own task rules.
            validate_mlip(mlip, sevennet_task, uma_task, mace_head,
                          aqcat_spin=aqcat_spin, aqcat_fidelity=aqcat_fidelity)
        else:
            validate_mlip(mlip, sevennet_task, uma_task, mace_head,
                          aqcat_spin=aqcat_spin, aqcat_fidelity=aqcat_fidelity)
            typer.echo(f"🧠 Using MLIP: {mlip}")
        _refuse_aqcat_limits(mlip, optimizer, resolved_mode is not None)

    # Rejected rather than ignored: a single model has no disagreement to
    # draw, and silently writing nothing leaves the user waiting for a figure
    # that was never going to appear.
    if uncertainty_plot and committee_config is None:
        typer.echo(
            "❌ --uncertainty-plot requires --committee.\n"
            "   The bands are the committee members' disagreement; a single "
            "model has none to plot.")
        raise typer.Exit(1)

    # Validate optimizer
    if optimizer.lower() not in OPTIMIZER_MAP:
        typer.echo(f"❌ Unknown optimizer: {optimizer}")
        typer.echo(f"   Available: {', '.join(OPTIMIZER_MAP.keys())}")
        raise typer.Exit(1)

    # Output directory
    output_dir = structure.parent

    # A leaked worker holds a CUDA context that makes the GPU look busy to
    # everyone else on the node, and cos-cluster has no scheduler to reap
    # orphans. So the committee's whole lifetime -- model loads included --
    # lives in one scope that closes it on every exit path, SIGTERM included.
    with contextlib.ExitStack() as committee_session:
        if committee_config is not None:
            committee_calc = committee_session.enter_context(
                started_committee(committee_config, output_dir,
                                  member_timeout, atoms))
            atoms.calc = committee_calc
        else:
            # Assign calculator
            typer.echo(f"⚙️  Attaching {mlip} calculator (device={device})...")
            if mlip.startswith("uma-"):
                typer.echo(f"   UMA task: {uma_task}")
            if mlip.startswith("mace-mh-"):
                typer.echo(f"   MACE head: {mace_head}")
            if mlip.startswith("7net"):
                typer.echo(f"   SevenNet task: {sevennet_task}")
            echo_aqcat_settings(mlip, aqcat_spin, aqcat_fidelity)
            atoms = setup_calculator(atoms, mlip, uma_task, device=device,
                                     mace_head=mace_head,
                                     sevennet_task=sevennet_task,
                                     aqcat_spin=aqcat_spin,
                                     aqcat_fidelity=aqcat_fidelity)

        # Run optimization
        typer.echo(f"\n🔧 Optimizer: {optimizer.upper()}")
        typer.echo(f"   fmax = {fmax} eV/Å")
        typer.echo(f"   max_steps = {max_steps}")
        typer.echo(f"   Output dir: {output_dir.resolve()}\n")

        run_context = RunContext(
            command="optimize",
            mode="one-off",
            param_sources=param_sources_from_ctx(ctx),
        )
        run_context.extra_inputs = {
            "structure": structure.name,
            "structure_abspath": str(structure.resolve()),
        }

        try:
            converged = run_optimization(
                atoms=atoms,
                optimizer=optimizer,
                fmax=fmax,
                max_steps=max_steps,
                trajectory=trajectory,
                logfile=logfile,
                output_dir=output_dir,
                model_name=mlip,
                verbose=verbose,
                relax_cell=resolved_mode or False,
                plot=plot,
                uncertainty_plot=uncertainty_plot,
                run_context=run_context,
                device_requested=device,
                device_resolved=_resolve_device(device),
                uma_task=uma_task,
                mace_head=mace_head,
                sevennet_task=sevennet_task,
                committee=committee_calc,
                committee_config=committee_config,
                uncertainty_threshold=uncertainty_threshold,
                aqcat_spin=aqcat_spin,
                aqcat_fidelity=aqcat_fidelity,
            )
        except CommitteeError as exc:
            typer.echo(f"❌ {exc}")
            raise typer.Exit(1)

    # Save parameters
    _write_params(output_dir / "opt_params.txt", mlip, uma_task, mace_head,
                  device, resolved_mode is not None,
                  structure.name, optimizer, fmax,
                  max_steps, converged, output_dir,
                  sevennet_task=sevennet_task,
                  committee_config=committee_config,
                  uncertainty_threshold=uncertainty_threshold,
                  aqcat_spin=aqcat_spin, aqcat_fidelity=aqcat_fidelity,
                  cell_mode=resolved_mode)

    # Print output summary
    typer.echo("\n✅ Optimization complete. Output files:")

    # Extract prefix from logfile for convergence filenames
    logfile_stem = Path(logfile).stem
    output_files = [
        trajectory,
        logfile,
        f"{logfile_stem}_convergence.csv",
        f"{logfile_stem}_final.vasp",
        "CONTCAR",
        "opt_params.txt"
    ]
    if committee_config is not None:
        output_files.insert(3, f"{logfile_stem}_committee.csv")
        output_files.insert(4, f"{logfile_stem}_committee_peratom.csv")
    if plot:
        output_files.insert(3, f"{logfile_stem}_convergence.png")
    # Existence-checked rather than listed on the flag alone: a run that
    # converged at step 0 has no band to draw and writes no figure, and a
    # listing that names a file which is not there is worse than a short one.
    uncertainty_png = f"{logfile_stem}_uncertainty.png"
    if uncertainty_plot and (output_dir / uncertainty_png).exists():
        output_files.insert(3, uncertainty_png)
    for file in output_files:
        typer.echo(f"   📄 {(output_dir / file).resolve()}")

    if not converged:
        typer.echo("\n⚠️  Warning: Optimization did not converge. Consider:")
        typer.echo("   - Increasing max_steps")
        typer.echo("   - Relaxing fmax threshold")
        typer.echo("   - Trying a different optimizer")

    report_committee_uncertainty(committee_calc, "the final geometry")


@app.command(cls=_RelaxCellCommand)
def batch(
    ctx: typer.Context,
    parent: Path = typer.Option(..., prompt=True,
        help="Parent directory; each immediate subdirectory holds one input structure."),
    input_name: str = typer.Option("*.vasp", "--input-name",
        help="Glob for the input structure inside each subdirectory. Default "
             "'*.vasp' expects exactly one .vasp file per subdir (the platform's "
             "own *_final.vasp outputs are ignored). Use e.g. 'POSCAR' or "
             "'init.vasp' for a fixed name."),
    mlip: str = typer.Option("auto", help=MLIP_HELP),
    uma_task: str = typer.Option(None, help=UMA_TASK_HELP),
    device: str = typer.Option("auto", help=DEVICE_HELP),
    mace_head: str = typer.Option(None, help=MACE_HEAD_HELP),
    sevennet_task: str = typer.Option(None, help=SEVENNET_TASK_HELP),
    optimizer: str = typer.Option("bfgs", help=f"Optimizer algorithm: {', '.join(OPTIMIZER_MAP.keys())}"),
    fmax: float = typer.Option(0.05, help="Force convergence threshold (eV/Å)"),
    max_steps: int = typer.Option(200, help="Maximum optimization steps"),
    relax_cell: str = typer.Option(
        None, "--relax-cell", metavar="[all|volume|shape]",
        help=RELAX_CELL_HELP + " Applied to every structure."),
    trajectory: str = typer.Option("opt.traj", help="Trajectory filename (per subdirectory)"),
    logfile: str = typer.Option("opt.log", help="Log filename (per subdirectory)"),
    skip_existing: bool = typer.Option(
        False, "--skip-existing",
        help="Skip subdirectories that already contain a CONTCAR (resume a partial batch)."),
    verbose: bool = typer.Option(False, help="Show per-structure optimization progress table"),
    plot: bool = typer.Option(False, "--plot/--no-plot", help=PLOT_HELP),
    aqcat_spin: str = typer.Option(None, help=AQCAT_SPIN_HELP),
    aqcat_fidelity: str = typer.Option(None, help=AQCAT_FIDELITY_HELP),
):
    """
    Relax a series of structures, loading the MLIP model only once.

    Discovers one input structure per immediate subdirectory of PARENT, builds
    the calculator a single time, and reuses it across every relaxation. Each
    structure is optimized in place (outputs written into its own subdirectory,
    exactly as ``optimize run``). A structure that errors or fails to converge
    is logged and the batch continues. A ``batch_summary.csv`` is written into
    PARENT.
    """
    resolved_mode = _resolve_cell_mode_or_exit(relax_cell)

    if not parent.is_dir():
        typer.echo(f"❌ Not a directory: {parent}")
        raise typer.Exit(1)

    if optimizer.lower() not in OPTIMIZER_MAP:
        typer.echo(f"❌ Unknown optimizer: {optimizer}")
        typer.echo(f"   Available: {', '.join(OPTIMIZER_MAP.keys())}")
        raise typer.Exit(1)

    # Detect or validate MLIP once for the whole batch.
    if mlip == "auto":
        mlip = detect_mlip()
        typer.echo(f"🧠 Auto-detected MLIP: {mlip}")
        # An auto-detected tag still has to satisfy its own task rules.
        validate_mlip(mlip, sevennet_task, uma_task, mace_head,
                      aqcat_spin=aqcat_spin, aqcat_fidelity=aqcat_fidelity)
    else:
        validate_mlip(mlip, sevennet_task, uma_task, mace_head,
                      aqcat_spin=aqcat_spin, aqcat_fidelity=aqcat_fidelity)
        typer.echo(f"🧠 Using MLIP: {mlip}")
    _refuse_aqcat_limits(mlip, optimizer, resolved_mode is not None)

    subdirs = sorted(d for d in parent.iterdir() if d.is_dir())
    if not subdirs:
        typer.echo(f"❌ No subdirectories found in {parent.resolve()}")
        raise typer.Exit(1)

    batch_info = BatchInfo(
        batch_id=new_batch_id(),
        driver="mliprun optimize batch",
        argv=list(sys.argv),
        root=str(parent.resolve()),
    )
    batch_sources = param_sources_from_ctx(ctx)

    # Build the calculator ONCE and reuse it for every structure. This is the
    # whole point of the batch command: the model load happens a single time.
    typer.echo(f"⚙️  Loading {mlip} calculator once (device={device})...")
    if mlip.startswith("uma-"):
        typer.echo(f"   UMA task: {uma_task}")
    if mlip.startswith("mace-mh-"):
        typer.echo(f"   MACE head: {mace_head}")
    if mlip.startswith("7net"):
        typer.echo(f"   SevenNet task: {sevennet_task}")
    echo_aqcat_settings(mlip, aqcat_spin, aqcat_fidelity)
    calc = build_calculator(mlip, uma_task, device=device, mace_head=mace_head,
                            sevennet_task=sevennet_task,
                            aqcat_spin=aqcat_spin,
                            aqcat_fidelity=aqcat_fidelity)

    typer.echo(f"\n🔧 Optimizer: {optimizer.upper()} | fmax={fmax} eV/Å | max_steps={max_steps}")
    typer.echo(f"   {len(subdirs)} subdirectories under {parent.resolve()}\n")

    results = []
    for subdir in subdirs:
        if skip_existing and (subdir / "CONTCAR").exists():
            typer.echo(f"⏭️  {subdir.name}: CONTCAR present, skipping")
            results.append({"subdir": subdir.name, "status": "skipped",
                            "converged": "", "steps": "", "energy_eV": "",
                            "walltime_s": "", "detail": "CONTCAR present"})
            continue

        try:
            structure = _find_input_structure(subdir, input_name)
        except ValueError as exc:
            typer.echo(f"⚠️  {subdir.name}: {exc} — skipping")
            results.append({"subdir": subdir.name, "status": "no_input",
                            "converged": "", "steps": "", "energy_eV": "",
                            "walltime_s": "", "detail": str(exc)})
            continue

        typer.echo(f"▶️  {subdir.name}: relaxing {structure.name}")
        t0 = time.perf_counter()
        try:
            atoms = read(structure)
            atoms.calc = calc  # reuse the single loaded model

            run_context = RunContext(
                command="optimize",
                mode="batch",
                batch=batch_info,
                param_sources=batch_sources,
            )
            run_context.extra_inputs = {
                "structure": structure.name,
                "structure_abspath": str(structure.resolve()),
            }

            converged = run_optimization(
                atoms=atoms,
                optimizer=optimizer,
                fmax=fmax,
                max_steps=max_steps,
                trajectory=trajectory,
                logfile=logfile,
                output_dir=subdir,
                model_name=mlip,
                verbose=verbose,
                relax_cell=resolved_mode or False,
                plot=plot,
                run_context=run_context,
                device_requested=device,
                device_resolved=_resolve_device(device),
                uma_task=uma_task,
                mace_head=mace_head,
                sevennet_task=sevennet_task,
                aqcat_spin=aqcat_spin,
                aqcat_fidelity=aqcat_fidelity,
            )
            walltime = time.perf_counter() - t0
            energy = atoms.get_potential_energy()

            _write_params(subdir / "opt_params.txt", mlip, uma_task, mace_head,
                          device, resolved_mode is not None,
                          structure.name, optimizer, fmax,
                          max_steps, converged, subdir,
                          sevennet_task=sevennet_task,
                          aqcat_spin=aqcat_spin,
                          aqcat_fidelity=aqcat_fidelity,
                          cell_mode=resolved_mode)

            status = "converged" if converged else "not_converged"
            icon = "✅" if converged else "⚠️"
            typer.echo(f"   {icon} {status} in {walltime:.1f}s "
                       f"(E={energy:.4f} eV)")
            results.append({"subdir": subdir.name, "status": status,
                            "converged": converged, "steps": "",
                            "energy_eV": f"{energy:.6f}",
                            "walltime_s": f"{walltime:.2f}", "detail": ""})
        except Exception as exc:  # noqa: BLE001 -- continue-on-failure by design
            walltime = time.perf_counter() - t0
            typer.echo(f"   ❌ error: {exc}")
            traceback.print_exc()
            results.append({"subdir": subdir.name, "status": "error",
                            "converged": "", "steps": "", "energy_eV": "",
                            "walltime_s": f"{walltime:.2f}",
                            "detail": str(exc)})

    # Write batch summary.
    summary_path = parent / "batch_summary.csv"
    fieldnames = ["subdir", "status", "converged", "steps", "energy_eV",
                  "walltime_s", "detail"]
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    n_ok = sum(1 for r in results if r["status"] == "converged")
    n_total = len(results)
    typer.echo(f"\n📊 Batch complete: {n_ok}/{n_total} converged.")
    typer.echo(f"   Summary: {summary_path.resolve()}")


def _write_params(param_file, mlip, uma_task, mace_head, device, relax_cell,
                  structure_name, optimizer, fmax, max_steps, converged,
                  output_dir, sevennet_task=None, committee_config=None,
                  uncertainty_threshold=None, aqcat_spin=None,
                  aqcat_fidelity=None, cell_mode=None):
    """Write the per-structure opt_params.txt (matches ``optimize run``)."""
    with open(param_file, "w", encoding="utf-8") as f:
        f.write("Geometry Optimization Parameters\n")
        f.write("=================================\n")
        f.write(f"MLIP model:        {mlip}\n")
        if committee_config is not None:
            f.write(f"Committee:         {committee_config.source_path}\n")
            f.write(f"  sha256:          {committee_config.sha256}\n")
            f.write(f"  mixed theory:    {committee_config.mixed_theory}\n")
            for spec in committee_config.members:
                f.write(f"  - {spec.name}: {spec.mlip} "
                        f"[{spec.level_of_theory}] gpu={spec.gpu} "
                        f"env={spec.env}\n")
            # Mirrors `threshold_source` in the run record (Task 5): no
            # default. Writing the removed fmax default here would put a
            # verdict nobody asked for into this artifact even though the
            # run record correctly recorded none.
            if uncertainty_threshold is None:
                f.write("Uncertainty thr.:  none\n")
            else:
                f.write(f"Uncertainty thr.:  {uncertainty_threshold} "
                        f"(explicit)\n")
        if mlip.startswith("uma-"):
            f.write(f"UMA task:          {uma_task}\n")
        if mlip.startswith("mace-mh-"):
            f.write(f"MACE head:         {mace_head}\n")
        if mlip.startswith("7net"):
            f.write(f"SevenNet task:     {sevennet_task}\n")
        if is_aqcat_tag(mlip):
            f.write(f"AQCat spin:        {aqcat_spin}\n")
            f.write(f"AQCat fidelity:    "
                    f"{resolve_aqcat_fidelity(aqcat_fidelity)}\n")
        f.write(f"Device:            {device}\n")
        f.write(f"Relax cell:        {relax_cell}\n")
        # Only when set, so existing parameter files stay byte-identical.
        if cell_mode in ("volume", "shape"):
            f.write(f"Cell mode:         {cell_mode}\n")
        f.write(f"Structure:         {structure_name}\n")
        f.write(f"Optimizer:         {optimizer.upper()}\n")
        f.write(f"fmax (eV/Å):       {fmax}\n")
        f.write(f"Max steps:         {max_steps}\n")
        f.write(f"Converged:         {converged}\n")
        f.write(f"Output dir:        {output_dir.resolve()}\n")


if __name__ == "__main__":
    app()
