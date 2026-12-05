# W&B destination

User preference, confirmed 2026-11-04:

- Organization: `jwwei-carnegie-mellon-university-org`
- Team / entity: `rl-distill`
- Project for the RL and OPD comparisons: `DAPO`
- Current authenticated W&B user: `jwwei`

Use `WANDB_ENTITY=rl-distill` explicitly for every new experiment. W&B routes
the run to the organization through its team; the organization name is not the
entity. The team is https://wandb.ai/rl-distill and the project is
https://wandb.ai/rl-distill/DAPO.

This workspace's ScaleTrain launcher reads
`.scale_train_supervisors/wandb_defaults.json`. It defaults new runs to this
team and preserves the recorded entities of existing runs. An explicit
`WANDB_ENTITY` in the launch environment overrides that default. Local W&B
SDK use from the repository root also defaults to this team via `wandb/settings`.

Automatic resumes must retain the original entity, project, and run ID.
Existing Gemma OPD and distilled-Qwen runs under `egarcial-cmu/DAPO` stay there;
their report links and histories are not migrated. New experiments need new
run IDs. This W&B preference does not change the ScaleTrain scheduling team.
