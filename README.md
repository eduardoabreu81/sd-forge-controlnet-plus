# 🎛️ ControlNet Plus

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![Version](https://img.shields.io/badge/Version-0.1.0-brightgreen)](https://github.com/eduardoabreu81/sd-forge-controlnet-plus)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

</div>

Use the ControlNets of newer models in Forge Neo's own **ControlNet Integrated** units. There is no new panel: put the file in your ControlNet folder and pick it in a unit, with the preprocessors, weight and steps you already know.

| Model | ControlNet | What it does |
| --- | --- | --- |
| **Qwen-Image 2.1** | [Qwen-Image-2.1-Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union) (7.55 GB) | Pose, Depth, Canny, Lineart, HED, MLSD, Scribble, Grayscale and inpainting, in one file |

> [!Important]
> No file of Forge Neo is changed, and its own ControlNets (SD 1.5, SDXL, Union, Anima) work as before.

---

## 📥 Installation

1. In the WebUI, go to **Extensions → Install from URL**
2. Paste `https://github.com/eduardoabreu81/sd-forge-controlnet-plus` and click **Install**
3. Restart the WebUI
4. Put the ControlNet file in `models/ControlNet`, and keep `union` in its name: Forge Neo then lists it under every Control Type

It needs an up-to-date Forge Neo, one that loads Qwen-Image 2.1 by itself.

## 🛠️ How to Use

### Control

1. Load a Qwen-Image 2.1 checkpoint
2. Open **ControlNet Integrated**, put a picture in a unit and enable it
3. Pick a **Control Type** and its preprocessor (`None` when the picture already is a skeleton or a depth map)
4. Pick the ControlNet and write a prompt that describes the whole picture

**Control Weight**, **Starting** and **Ending Control Step** work as usual. A mask drawn on the unit limits the control to that part.

### Inpainting

- Pick the **Inpaint** Control Type (`inpaint_only` keeps the rest of the picture untouched) and draw the mask
- **With a control too**: use one unit for the control and another for the inpainting, with the same ControlNet, weight and steps. They run as one, which is how the model was trained to take both, and take no longer than one unit

## 💡 Tips

- Lower the **Control Weight** when the picture follows the control too closely
- **Control Mode** has no effect on this ControlNet; the message under the picture says so when it is set
- Two units with different controls add up, and each one takes its own time
- Pictures made in tiles (MultiDiffusion) are not supported yet: the ControlNet is left out, and the message under the picture says so

## 🙏 Credits

- **[alibaba-pai](https://huggingface.co/alibaba-pai)** - the ControlNet, released under the Qwen Research License
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** - the implementation this one is ported from
- **[Haoming02](https://github.com/Haoming02)** - Forge Neo
