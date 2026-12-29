# ControlNet Plus for Forge Neo
# Entry point: adds control models to the list Forge Neo's own ControlNet units go through when they load a file. The
# units, the preprocessors and Forge's own control models stay as they are.

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import backend.nn.qwen21  # noqa: F401  only Forge Neo has it
except ImportError:
    print("[ControlNet Plus] this extension needs an up-to-date Forge Neo (neo branch); nothing was changed")
else:
    try:
        from modules_forge.shared import add_supported_control_model

        from lib_cnplus.qwen21.patcher import QwenImage21ControlPatcher
        from lib_cnplus.zimage.patcher import ZImageControlPatcher

        for patcher in (QwenImage21ControlPatcher, ZImageControlPatcher):
            add_supported_control_model(patcher)
    except Exception:
        print("[ControlNet Plus] failed to enable, Forge Neo is unchanged:")
        traceback.print_exc()
