# Committee Stress Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `optimize run --committee --relax-cell all|volume|shape` relaxes the cell on the members' mean stress and reports their stress spread.

**Architecture:** members return stress over the existing JSON pipe only when the driver asks; `CommitteeCalculator` averages it like forces and reduces the spread to one number per step; `run_optimization` turns stress on for cell relaxations and refuses a member that cannot predict stress before the first step.

**Tech Stack:** Python 3.10+, ASE (`ase.units.GPa`), pytest, the reserved `emt` member tag for GPU-free tests.

**Spec:** `docs/superpowers/specs/2026-12-04-committee-stress-design.md`

## Global Constraints

- `protocol.py` stays stdlib-only (its module docstring forbids numpy/ASE imports).
- Positions-only committee runs send no stress flag and must behave exactly as before.
- Stress units on the wire: eV/Å³, ASE Voigt order `[xx, yy, zz, yz, xz, xy]`, ASE sign convention. Reported spread: GPa (`value / ase.units.GPa`).
- Spread statistic: standard deviation across members with `ddof=1` per Voigt component, then the max over the 6 components.
- `PROTOCOL_VERSION` goes from 1 to 2.
- No stress threshold, no flag, no change to `--uncertainty-threshold`.
- Run-record schema stays 6; the new key is an additive amendment documented in `docs/OUTPUTS.md` (same practice as the 2026-09-08 sigma-masking amendment).
- Run tests from the worktree with `PYTHONPATH=src ../mlip_platform/.venv/bin/python -m pytest ...` (the venv's editable install points at the main checkout).

## Review Focus

1. A committee reused across structures: a cell run followed by a positions-only run must stop requesting stress (`want_stress` reset). Test in Task 4.
2. A member reply that omits `stress` or returns a wrong shape/NaN when asked: must raise a `MemberError`/`CommitteeError` naming the member, never average a partial set. Test in Tasks 2 and 3.
3. ASE asking for `stress` on a committee whose `want_stress` is False (Python API user calling `atoms.get_stress()` directly): must still work, by requesting stress for that evaluation. Test in Task 3.
4. A worker from an old install (protocol 1) talking to a new driver: must fail at load with the existing protocol-mismatch message. Covered by the version bump; asserted in Task 1.
5. A slab (`pbc=(T,T,F)`) run positions-only must not touch stress at all (UMA rejects stress on non-3D-periodic cells in some versions). Test in Task 4.

---

### Task 1: Protocol and worker carry stress

**Files:**
- Modify: `src/mliprun/core/committee/protocol.py` (`PROTOCOL_VERSION`, `calc_request`)
- Modify: `src/mliprun/core/committee/worker.py` (`_handle_calc`, load branch of `main`)
- Test: `tests/test_committee_protocol.py`, `tests/test_committee_worker.py`

**Interfaces:**
- Produces: `calc_request(numbers, positions, cell, pbc, stress: bool = False) -> dict` with key `"stress": bool`; `PROTOCOL_VERSION == 2`; worker calc response gains `"stress": [6 floats]` only when the request had `"stress": True`; worker load response gains `"has_stress": bool` (`"stress" in calc.implemented_properties`).

- [ ] **Step 1: Write failing tests**
  - `test_calc_request_stress_flag_defaults_false`: `calc_request(...)["stress"] is False`; with `stress=True` it is `True`; `encode`/`decode` round-trips it.
  - `test_protocol_version_is_2`: `protocol.PROTOCOL_VERSION == 2`.
  - `test_worker_returns_stress_when_asked` (existing worker test style, `emt` tag, Cu fcc a=3.7 cubic): response has `len(stress) == 6`, values equal `EMT` `atoms.get_stress(voigt=True)` to 1e-10.
  - `test_worker_omits_stress_by_default`: no `"stress"` key in the calc response.
  - `test_worker_load_reports_has_stress`: load of `emt` returns `has_stress is True`.
- [ ] **Step 2: Run** `PYTHONPATH=src ../mlip_platform/.venv/bin/python -m pytest tests/test_committee_protocol.py tests/test_committee_worker.py -q` — expect the new tests to FAIL.
- [ ] **Step 3: Implement.** In `_handle_calc`, when `request.get("stress")`, add `stress=np.asarray(atoms.get_stress(voigt=True), float).tolist()`. In the load branch, add `has_stress=bool("stress" in getattr(calc, "implemented_properties", ()))`.
- [ ] **Step 4: Run** the same command — all PASS.
- [ ] **Step 5: Commit** `feat(committee): stress flag in the worker protocol (v2)`.

### Task 2: RemoteMember requests and validates stress

**Files:**
- Modify: `src/mliprun/core/committee/remote.py` (`RemoteMember.__init__`, `start`, `calculate`)
- Test: `tests/test_committee_remote.py`

**Interfaces:**
- Consumes: Task 1 protocol.
- Produces: `RemoteMember.has_stress: bool` (set in `start()` from the load response; `False` when the key is absent); `RemoteMember.calculate(numbers, positions, cell, pbc, stress: bool = False)` returns `(energy, forces)` when `stress` is False and `(energy, forces, stress_list)` when True. Missing or non-6-length `stress` when asked raises `MemberError(self.name, "malformed calc response: ...")`.

- [ ] **Step 1: Write failing tests** (real `emt` RemoteMember, as the file already does): `test_member_has_stress_after_start` (`True`); `test_member_calculate_returns_stress_when_asked` (3-tuple, `len == 6`); `test_member_calculate_two_tuple_by_default`.
- [ ] **Step 2: Run** `... -m pytest tests/test_committee_remote.py -q` — new tests FAIL.
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run** — PASS.
- [ ] **Step 5: Commit** `feat(committee): RemoteMember returns stress on request`.

### Task 3: CommitteeCalculator averages stress and reports its spread

**Files:**
- Modify: `src/mliprun/core/committee/calculator.py` (new `stress_statistics`, `CommitteeCalculator.implemented_properties`, `__init__`, `calculate`, `_evaluate`, `_validate` or a sibling, new `members_without_stress`, trace writer `__init__`/`write_step`, `uncertainty_summary`)
- Test: `tests/test_committee_stats.py`, `tests/test_committee_calculator.py`, `tests/test_committee_outputs.py`

**Interfaces:**
- Consumes: Task 2 `RemoteMember.calculate(..., stress=...)`, `has_stress`.
- Produces:
  - `stress_statistics(stresses) -> dict` with `stress_mean` (ndarray shape (6,), eV/Å³) and `stress_sigma_max_GPa` (float); `ValueError` if shape is not (M, 6) or M < 2.
  - `CommitteeCalculator.implemented_properties = ["energy", "free_energy", "forces", "stress"]`.
  - `CommitteeCalculator.want_stress: bool = False` (attribute).
  - `CommitteeCalculator.members_without_stress() -> list[str]` (names whose `getattr(m, "has_stress", False)` is False).
  - `_evaluate(atoms, stress: bool = False)`: requests stress from every member when `stress` is True; `latest` gains `stress_mean` and `stress_sigma_max_GPa` (both `None` when stress not requested).
  - `calculate`: evaluates with `stress = self.want_stress or "stress" in properties`; sets `results["stress"] = stress_mean` when present.
  - Trace CSV column `stress_sigma_max_GPa`, inserted right after `sigma_mean_all_eV_per_A`; empty string when `None`.
  - `uncertainty_summary(...)` result gains `stress_sigma_max_final_GPa` (`latest["stress_sigma_max_GPa"]`, or `None`).

- [ ] **Step 1: Write failing tests**
  - `test_stress_statistics_mean_and_spread`: stresses `[[0,0,0,0,0,0],[2*GPa,0,0,0,0,0]]` (ase.units.GPa) → `stress_mean[0] == GPa`, `stress_sigma_max_GPa == pytest.approx(2/sqrt(2))`.
  - `test_stress_statistics_rejects_bad_shape`: shape (2, 3) → `ValueError`.
  - `test_committee_stress_matches_emt`: two `emt` members, Cu fcc a=3.7 cubic, `want_stress=True`, `atoms.get_stress()` equals single-EMT stress to 1e-10, `latest["stress_sigma_max_GPa"] == 0.0`.
  - `test_get_stress_without_want_stress_still_works` (Review Focus 3): `want_stress` False, `atoms.get_stress()` returns the EMT value.
  - `test_malformed_member_stress_is_named` (Review Focus 2): a fake member whose `calculate(..., stress=True)` returns a 3-element stress → `CommitteeError` whose message contains that member's name.
  - `test_members_without_stress`: fake members with `has_stress` True/False → returns the False names.
  - `test_trace_has_stress_column` (outputs file): header contains `stress_sigma_max_GPa`; a positions-only row writes `""` there.
  - `test_summary_has_stress_key`: `uncertainty_summary([], None)["stress_sigma_max_final_GPa"] is None`.
- [ ] **Step 2: Run** `... -m pytest tests/test_committee_stats.py tests/test_committee_calculator.py tests/test_committee_outputs.py -q` — new tests FAIL.
- [ ] **Step 3: Implement** as in Interfaces; NaN or wrong length in any member's stress raises `CommitteeError` naming the member (same pattern as the force check in `_validate`), and closes the committee as `_evaluate` already does on validation failure.
- [ ] **Step 4: Run** the same command, then the whole committee suite `... -m pytest tests -q -k committee` — all PASS.
- [ ] **Step 5: Commit** `feat(committee): mean stress and stress spread`.

### Task 4: Cell relaxation through `run_optimization` and the CLI

**Files:**
- Modify: `src/mliprun/core/optimize.py` (`run_optimization`, inside the existing `if committee is not None:` block)
- Test: `tests/test_committee_optimize.py`, `tests/test_committee_cli.py`

**Interfaces:**
- Consumes: Task 3 `want_stress`, `members_without_stress()`, `CommitteeError`.
- Produces: in `run_optimization`, after `resolved_mode` is known and before `RunRecord.begin`: `committee.want_stress = resolved_mode is not None`; if `resolved_mode is not None` and `committee.members_without_stress()` is non-empty, raise `CommitteeError("--relax-cell needs stress from every committee member; these cannot predict it: <names>")`.

- [ ] **Step 1: Write failing tests**
  - `test_committee_relax_cell_converges` (core): two `emt` members, Cu fcc cubic a=3.75 (strained), `relax_cell="all"`, `optimizer="fire"`, `fmax=0.01`, `max_steps=500`, committee CSV via the existing helpers → run converges, final `a` within 0.005 Å of a single-EMT `relax_cell="all"` run on the same input, and every CSV row has a numeric `stress_sigma_max_GPa` equal to 0.0.
  - `test_committee_relax_cell_refuses_member_without_stress`: committee whose member has `has_stress = False` (fake member or patched attribute after `start()`) → `CommitteeError` mentioning the member name, and no `opt.traj` written.
  - `test_committee_reused_positions_only_stops_stress` (Review Focus 1): same committee, a `relax_cell="all"` run then a positions-only run → after the second run `committee.want_stress is False` and its CSV `stress_sigma_max_GPa` cells are empty.
  - `test_committee_slab_positions_only_no_stress` (Review Focus 5): Cu(111) slab `pbc=(T,T,F)`, positions-only → CSV stress column empty.
  - CLI (`test_committee_cli.py`, existing invoke style with an `emt` committee.yaml): `optimize run --structure POSCAR --committee committee.yaml --relax-cell all --optimizer fire --fmax 0.02` exits 0 and `opt_committee.csv` has the `stress_sigma_max_GPa` column.
- [ ] **Step 2: Run** `... -m pytest tests/test_committee_optimize.py tests/test_committee_cli.py -q` — new tests FAIL (the CLI one with `PropertyNotImplementedError` or the refusal message missing).
- [ ] **Step 3: Implement** as in Interfaces.
- [ ] **Step 4: Run** the same command, then the full suite `... -m pytest -q` — all PASS (record the count).
- [ ] **Step 5: Commit** `feat(optimize): committee cell relaxation (--committee --relax-cell)`.

### Task 5: Documentation

**Files:**
- Modify: `docs/CLI.md` (committee section: `--relax-cell` now supported; cell follows the mean stress; refusal rule), `docs/OUTPUTS.md` (column table of `<name>_committee.csv`: `stress_sigma_max_GPa`; `results.committee_uncertainty`: `stress_sigma_max_final_GPa`; schema-6 amendment note dated 2026-12-04), `CHANGELOG.md` (Unreleased: Added).

- [ ] **Step 1:** Write the three doc changes; each new column/key states units (GPa), population (max over 6 Voigt components, `ddof=1`), and that it is empty/null for positions-only runs.
- [ ] **Step 2:** Run `grep -n "stress_sigma_max" docs/CLI.md docs/OUTPUTS.md CHANGELOG.md` — at least one hit in OUTPUTS.md for each of the two names, one in CHANGELOG.md.
- [ ] **Step 3: Commit** `docs: committee stress outputs and --relax-cell support`.
