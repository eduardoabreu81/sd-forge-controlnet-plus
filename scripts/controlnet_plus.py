# ControlNet Plus for Forge Neo
# Entry point: adds control models to the list Forge Neo's own ControlNet units go through when they load a file. The
# units, the preprocessors and Forge's own control models stay as they are.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ENABLED = False

try:
    import backend.nn.qwen21  # noqa: F401  only Forge Neo has it
except ImportError:
    print("[ControlNet Plus] this extension needs an up-to-date Forge Neo (neo branch); nothing was changed")
else:
    try:
        from modules_forge.shared import add_supported_control_model

        from lib_cnplus import reference
        from lib_cnplus.krea.forward import release
        from lib_cnplus.krea.patcher import KreaDepthLora, KreaPoseLora
        from lib_cnplus.moss.patcher import MossControlLora
        from lib_cnplus.qwen21.patcher import QwenImage21ControlPatcher
        from lib_cnplus.zimage.patcher import ZImageControlPatcher

        for patcher in (QwenImage21ControlPatcher, ZImageControlPatcher, MossControlLora, KreaPoseLora,
                        KreaDepthLora):
            add_supported_control_model(patcher)
        ENABLED = True
    except Exception:
        print("[ControlNet Plus] failed to enable, Forge Neo is unchanged:")
        traceback.print_exc()

if ENABLED:
    from modules import script_callbacks, scripts

    def list_pose_files():
        """Forge lists a file under OpenPose by "openpose" in its name; MOSS-Image's says "pose_control"."""
        from modules_forge.shared import supported_preprocessors

        for preprocessor in supported_preprocessors.values():
            if "OpenPose" in preprocessor.tags:
                preprocessor.model_filename_filters = [*preprocessor.model_filename_filters, "pose_control",
                                                       "pose-control"]

    script_callbacks.on_before_ui(list_pose_files)

    class ControlNetPlus(scripts.Script):
        """No interface: the control LoRAs that need the text encoder to see the control image take part here, before
        the prompts are encoded."""

        def title(self):
            return "ControlNet Plus"

        def show(self, is_img2img):
            return scripts.AlwaysVisible

        def ui(self, is_img2img):
            return []

        def before_process(self, p, *args):
            reference.forget(p)

        def process_batch(self, p, *args, **kwargs):
            reference.activate(p)

        def process_before_every_sampling(self, p, *args, **kwargs):
            reference.start_pass(p)

        def post_sample(self, p, ps, *args):
            release(p.sd_model.forge_objects.unet)
