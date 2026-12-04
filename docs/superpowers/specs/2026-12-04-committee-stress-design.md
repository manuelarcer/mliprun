# Committee stress: cell relaxation with a committee

Date: 2026-12-04. Status: approved by Juan (chat, 2026-12-04).

## Intent

`optimize run --committee --relax-cell` crashes with `PropertyNotImplementedError:
stress property not implemented` after loading every model: `CommitteeCalculator`
implements energy and forces only, and the worker protocol never carries stress.
The committee benchmark (`~/computers/mliprun/committee-mlip/benchmark`) needs
committee-relaxed bulks, so the slabs are cut from a bulk at the committee's own
level of theory (canon S7). Goal: the cell follows the members' mean stress, as
positions already follow their mean force, and the members' stress disagreement is
reported.

## Goals

- `optimize run --committee --relax-cell all|volume|shape` works.
- Mean stress drives the cell; the per-step stress spread is written out.
- A committee whose member cannot predict stress is refused after load, before the
  first step, naming the member.
- Positions-only committee runs are unchanged in behaviour and cost.

## Non-goals

- No stress threshold or flag (unlike `--uncertainty-threshold` for forces).
- No stress for `singlepoint run --committee` or `freq run --committee`.
- No AQCat25 committee membership (still refused).

## Approaches

1. **Members return stress on request (chosen).** The calc request carries a
   `stress` flag; only cell relaxations set it. Mean stress is the derivative of
   the mean energy with respect to strain, consistent with the mean force.
2. Finite-difference stress from member energies: 12+ extra evaluations per step,
   nothing gained over the models' analytic stress. Rejected.
3. Per-member cell relaxation, mean lattice: no code change, but the cell is not
   relaxed by the committee. Offered to Juan; he chose 1.

## Design

- `protocol.py`: `calc_request(..., stress=False)` adds `"stress": bool`;
  `PROTOCOL_VERSION` 1 → 2 so a stale worker install fails loudly. The load
  response gains `"has_stress": bool` (whether `"stress"` is in the calculator's
  `implemented_properties`).
- `worker.py`: when the request asks for stress, return
  `stress` = `atoms.get_stress(voigt=True)` (6 floats, eV/Å³, ASE sign convention).
- `calculator.py`: `"stress"` in `implemented_properties`; request stress from the
  members only when ASE asks for it; `results["stress"]` = member mean;
  `stress_sigma_max` = max over the 6 Voigt components of the member standard
  deviation (`ddof=1`, as for forces).
- Up-front check: when `--relax-cell` is set, every member's `has_stress` must be
  true after `start()`, otherwise exit with an error naming the member(s).
- Outputs: `<name>_committee.csv` gains `stress_sigma_max_GPa` (empty for
  positions-only runs); `results.committee_uncertainty` gains
  `stress_sigma_max_final_GPa` (null for positions-only runs).
- Docs: `docs/CLI.md` (committee section: `--relax-cell` now supported),
  `docs/OUTPUTS.md` (new column and record key), `CHANGELOG.md`.

## Tests

- Unit: protocol round trip with the stress flag; mean and spread of stress in the
  statistics function.
- End-to-end, no GPU: two `emt` members, `optimize run --committee --relax-cell all`
  on a strained Cu cell converges, and the CSV carries `stress_sigma_max_GPa`.
- Refusal: a member reporting `has_stress: false` stops a `--relax-cell` run
  before the first step.

## Left to the builder

Exact function boundaries, how the CSV writer receives the stress spread, and
test fixtures, following the existing committee code.
