"""Spawn the two deep stages on the DEPLOYED e07-laya app (fire-and-forget; independent of this client).

Record of the E07 recovery (20 November 2026, 08:04 UTC+3; ../CLOUD.md "Kesinti ve kurtarma"). The code below is
the script that was run then (from %TEMP%\\e07_modal\\spawn_deep.py); only this docstring was added in the repo.
After `modal run --detach ...::plan` lost its orchestrator (plan_remote was cancelled when the local client
stopped), the same committed launcher was deployed and the two deep stages were spawned on the deployed app:

    modal deploy <E07>/cloud/modal_e07.py                 # app "e07-laya" stays deployed until `modal app stop`
    python -I <E07>/cloud/spawn_deep.py [stage ...]       # default: deep423 deepfull; returns immediately

A spawned call on a deployed app does not depend on the client, so the client may exit at once. Each stage runs
run.py on its own L40S container with the same arguments as the plan (commit, tag, --deep full, --amp bf16,
--gc-tokens 2048, --save-checkpoint-for arcc, --vram-cap auto) and the per-stage timeout of modal_e07.py.
For another commit or setting, change COMMIT (and the spawn arguments); the module path below is the local
checkout of this file. Stop the deployed app afterwards (`modal app stop e07-laya`).
"""
import sys
import modal

sys.path.insert(0, r"<LOCAL_WORKSPACE>\adaptive-llm-routing\thesis\experiments\07_deep_finetune_long_context\cloud")
import modal_e07 as m

COMMIT = "1d834b2092e9dee353b2546961c130d8d31222e0"
GPU = "L40S"
tag = m.default_tag(GPU, "full", "bf16", 2048)
fn = modal.Function.from_name(m.APP_NAME, "run_stage")
for stage in sys.argv[1:] or ["deep423", "deepfull"]:
    timeout = int(3600 * min(24, m.stage_timeout_h(stage, GPU)))
    call = fn.with_options(gpu=GPU, timeout=timeout).spawn(
        stage, COMMIT, tag, deep="full", amp="bf16", gc_tokens=2048, save_checkpoint_for="arcc", vram_cap="auto")
    print(stage, "call", call.object_id, "tag", tag, "timeout_s", timeout, flush=True)
