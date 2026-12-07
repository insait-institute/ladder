# Changelog

Every release of this repository is listed here, newest first. Releases follow
[semantic versioning](https://semver.org): a change to the benchmark itself (task set, scene
layouts, success predicates, step budgets) bumps the major version, so that scores reported against
different major versions are never compared.

## [1.4.0] - 2026-12-07

RobotArena's "in" check is fixed for the toy pan; the affected results are re-scored.

- RobotArena-Long, "put X in Y": the container's opening is now centered on its base (its bottom
  centimeter), not on its bounding box. The toy pan's handle shifted the box 2.9 cm, so a fork resting
  in the bowl on the far side failed, and one hanging over the handle side succeeded. Only the toy
  pan's tasks (`scene36_1goal`, `scene36_2goal`) change; the pots' openings move by 0.4 mm or less.
- Earlier results of the two tasks were re-scored from their logged object positions. A failure
  becomes a success when its log shows the new predicate met by more than the log's 1 cm resolution:
  - GPT-Policy, `scene36_2goal` episode 1; PSP-Agent, `scene36_2goal` episode 2;
  - on LADDER-Lite, `scene36_1goal`: GPT-Policy with Claude Opus 5.5 (episode 7), Gemini 4 Carbon
    (episode 2) and Claude Fable 5.2 (episode 1).

  Successes stay as they were: the old predicate ended those episodes, so their outcome under the new
  one is not known. Episode logs stay as run; the leaderboard and the episode index of the evaluation
  dataset carry the new verdicts. The paper reports the 1.x scores.

## [1.3.0] - 2026-12-05

Results of earlier versions stay valid: the benchmark itself is unchanged.

- New LADDER-Lite entry: GPT-Policy with Gemini 4 Neon.

## [1.2.0] - 2026-11-19

Results of earlier versions stay valid: the benchmark itself is unchanged.

- New LADDER-Lite entry: GPT-Policy with Claude Fable 5.2.

## [1.1.0] - 2026-11-12

Results of earlier versions stay valid: the benchmark itself is unchanged.

- New LADDER-Lite entry: GPT-Policy with Gemini 4 Carbon.
- Leaderboard: submissions may be scored on LADDER-Lite only, and external entries are tagged. PAT is
  the first external entry (all three suites, self-reported).
- GPT-Policy: an opt-in `json_schema_output` setting makes endpoints that support it enforce the
  reply schema; the Gemini 4 Carbon configuration uses it.
- API cost: output and reasoning tokens are logged without overlap on every endpoint, and the
  LADDER-Lite costs were corrected (Claude Opus 5.5 counted its reasoning twice).
- Docs: running the suites with LeRobot EnvHub.

## [1.0.0] - 2026-10-22

First public release.

- The three benchmark suites: RoboLab-Long (44 tasks), SimplerEnv-Long (54 tasks) and
  RobotArena-&infin;-Long (47 tasks), with their programmatic per-subgoal success predicates.
- Ten baseline methods: the orchestrator and its configurations, PSP-Agent, and the
  adapters for VoLo, CaP-X, TiPToP and GPT-Policy.
- The low-level policies: the Bridge policy ([`INSAIT-Institute/LADDER-Bridge-Policy`](https://huggingface.co/INSAIT-Institute/LADDER-Bridge-Policy))
  and pi0.5 (DROID, from openpi).
- The baseline rollouts: every episode's log and video in
  [`INSAIT-Institute/LADDER-Evaluation-Episodes`](https://huggingface.co/datasets/INSAIT-Institute/LADDER-Evaluation-Episodes), browsable with the eval dashboard.
- Your own system: a policy served from any Python environment, an orchestrator or an agent plugs
  into `scripts/eval.sh` with one short file (`examples/`).
- Leaderboard submissions by pull request (`leaderboard/`), scored from the episode logs exactly as
  the paper's systems are (`scripts/leaderboard.py`).
- The files the build downloads (simulation assets, model weights and third-party sources) are
  attached to this release, each archive with its original license. The two weight files are
  covered by their projects' licenses: `m2t2.pth` by the NVIDIA License (non-commercial, in
  `m2t2_src.tar.gz`) and `sam2.1_hiera_large.pt` by Apache-2.0 (in `sam2_src.tar.gz`).

[1.1.0]: https://github.com/insait-institute/ladder/releases/tag/v1.1.0
[1.0.0]: https://github.com/insait-institute/ladder/releases/tag/v1.0.0
