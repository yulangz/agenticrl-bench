"""Start AReaL's normal rollout guard with a scheduler-side receipt observer."""
from areal.engine import sglang_model_patches
from areal.infra.rpc.rpc_server import main


def instrument(command):
    if command[1:3] == ["-m", "areal.engine.awex.plugins.sglang_plugin"]:
        return [*command[:2], "ep_sglang", *command[3:]]
    return original(command)


if __name__ == "__main__":
    original = sglang_model_patches.wrap_server_command
    sglang_model_patches.wrap_server_command = instrument
    main()
