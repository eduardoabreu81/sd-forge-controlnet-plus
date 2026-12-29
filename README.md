<p align="center">
  <img src=".github/banner.jpg" alt="ControlNet Plus for Forge Neo banner"/>
</p>

# 🎛️ ControlNet Plus

<div align="center">

[![Forge Neo](https://img.shields.io/badge/Forge-Neo-blue)](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)
[![Version](https://img.shields.io/badge/Version-0.1.0-brightgreen)](https://github.com/eduardoabreu81/sd-forge-controlnet-plus)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green.svg)](LICENSE)

> **Extension for [Stable Diffusion WebUI Forge - Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo)**

</div>

Use the ControlNets of newer models in Forge Neo's own **ControlNet Integrated** units. There is no new panel: put the file in your ControlNet folder and pick it in a unit, with the preprocessors, weight and steps you already know.

<p align="center"><img src=".github/images/poses.jpg" alt="Two OpenPose skeletons, a climber with one hand on the mat and a skater on one leg, and the photos Krea 2, MOSS-Image, Z-Image Turbo and Qwen-Image 2.1 made with each one" width="1000"></p>

| Model | File | What it does |
| --- | --- | --- |
| **Qwen-Image 2.1** | [Fun-Controlnet-Union](https://huggingface.co/alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union) (7.55 GB, [INT8](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/main/model_patches) 3.78 GB) | Pose, Depth, Canny, Lineart, HED, MLSD, Scribble, Grayscale and inpainting |
| **Z-Image Turbo** | [Fun-Controlnet-Union 2.1](https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1) (6.71 GB, lite 2.02 GB) | Pose, Depth, Canny, HED, MLSD, Scribble, Gray and inpainting; **Tile** is a separate file there |
| **Z-Image** (base) | [Fun-Controlnet-Union 2.1](https://huggingface.co/alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1) (6.71 GB) | The same as Turbo's |
| **MOSS-Image** | Control LoRAs by thedeoxen (290 MB each): [pose](https://huggingface.co/thedeoxen/MOSS-Image-pose-control-lora), [depth](https://huggingface.co/thedeoxen/MOSS-Image-depth-control-lora), [canny](https://huggingface.co/thedeoxen/MOSS-Image-canny-control-lora), [lineart](https://huggingface.co/thedeoxen/MOSS-Image-lineart-control-lora), [scribble](https://huggingface.co/thedeoxen/MOSS-Image-scribble-control-lora), [normal](https://huggingface.co/thedeoxen/MOSS-Image-normal-control-lora), [segmentation](https://huggingface.co/thedeoxen/MOSS-Image-segmentation-control-lora) | One control each |
| **Krea 2** | [Pose](https://huggingface.co/thedeoxen/Krea-2-pose-controlnet) (229 MB), [depth](https://huggingface.co/Patil/Krea-2-depth-controlnet) (862 MB) | One control each |

You need one file for the model you use, not all of them. MOSS-Image's and Krea 2's are LoRAs inside, but there is nothing to add to the prompt: they go in the ControlNet folder and are picked in the unit, like the others.

> [!Important]
> No file of Forge Neo is changed, and its own ControlNets (SD 1.5, SDXL, Union, Anima) work as before.

---

## 🆕 What's New

### v0.1.0 - First Release

- **ControlNets for Qwen-Image 2.1, Z-Image, MOSS-Image and Krea 2** - in Forge Neo's own ControlNet Integrated units, with the preprocessors, weight and steps you already know
- **Qwen-Image 2.1 and Z-Image** - one Union file for Pose, Depth, Canny, HED, MLSD, Scribble and Gray, Lineart on Qwen-Image 2.1, a region drawn on the unit, and a separate Tile file for Z-Image Turbo
- **MOSS-Image** - seven control LoRAs: pose, depth, canny, lineart, scribble, normal and segmentation
- **Krea 2** - pose and depth, alone or together
- **Inpainting on Qwen-Image 2.1 and Z-Image** - a mask alone, or with a control in another unit
- **One file for every version of a model** - the same control file works on its Turbo, base, finetuned and quantized (INT8...) checkpoints. Only Z-Image needs two: one for Turbo and another for the base model

Full version history: [Changelog](https://github.com/eduardoabreu81/sd-forge-controlnet-plus/wiki/Changelog) on the wiki.

---

## 📥 Installation

1. In the WebUI, go to **Extensions → Install from URL**
2. Paste `https://github.com/eduardoabreu81/sd-forge-controlnet-plus` and click **Install**
3. Restart the WebUI
4. Put the files in `models/ControlNet`, the control LoRAs too, and keep their names: Forge Neo lists each one under a Control Type by its name (`union` under all of them)

It needs an up-to-date Forge Neo, one that loads Qwen-Image 2.1 by itself.

## 🛠️ How to Use

### Control

1. Load a checkpoint of the ControlNet's model
2. Open **ControlNet Integrated**, put a picture in a unit and enable it
3. Pick a **Control Type** and its preprocessor (`None` when the picture already is a skeleton or a depth map)
4. Pick the ControlNet and write a prompt that describes the whole picture

| | Qwen-Image 2.1, Z-Image | MOSS-Image, Krea 2 pose | Krea 2 depth |
| --- | --- | --- | --- |
| **Control Weight** | ✅ | ✅ | ✅ |
| **Starting / Ending Control Step** | ✅ | the whole generation | ✅ |
| **A mask drawn on the unit** limits the control | ✅ | ❌ | ❌ |

What does not apply to a file is said under the picture.

<p align="center"><img src=".github/images/depth.jpg" alt="A depth map of a narrow street and the flower market that Krea 2, MOSS-Image, Z-Image Turbo and Qwen-Image 2.1 made with it" width="1000"></p>

### MOSS-Image

<p align="center"><img src=".github/images/moss-controls.jpg" alt="Canny, lineart, scribble, normal and segmentation maps of the same street, and the MOSS-Image picture made with each one" width="1000"></p>

- Set **Settings > Stable Diffusion > [Moss-Image] Reference Method** to `ai-toolkit`: with `Disable`, Forge Neo leaves out the part of the text encoder that reads the control image
- The LoRAs were made for MOSS-Image-SFT, with 30 steps and CFG 4
- In img2img, the input picture stays an img2img picture; only ImageStitch's pictures are references

### Inpainting

For Qwen-Image 2.1 and Z-Image (not its first Union version).

- Pick the **Inpaint** Control Type (`inpaint_only` keeps the rest of the picture untouched) and draw the mask
- **With a control too**: use one unit for the control and another for the inpainting, with the same ControlNet, weight and steps. They run as one, which is how the model was trained to take both, and take no longer than one unit

### Tile

<p align="center"><img src=".github/images/tile.jpg" alt="Part of a street photo enlarged 1.5x, and the same part after Z-Image Turbo with the Tile ControlNet: sharper stones, wall and bicycle" width="1000"></p>

For Z-Image. In img2img, use the enlarged picture as the input and as the unit's picture, with the Tile file, a weight of 0.6 and a denoising strength of 0.6.

## 💡 Tips

- Lower the **Control Weight** when the picture follows the control too closely
- **Qwen-Image 2.1, weight 0.7**: at 1, a photo prompt sometimes comes out as a drawing or as a card with made-up text; at 0.7 the pose stays and the photo is back. Another seed also helps
- **Qwen-Image 2.1, editing a picture**: to give a person another pose, adding the skeleton as a second reference in **ImageStitch Integrated** keeps the scene better than a ControlNet; with a ControlNet, use a weight of 0.7. For clothes and backgrounds, no control is needed
- **Qwen-Image 2.1, Lineart**: use the `lineart_standard` preprocessor. With the thinner lines of `lineart_realistic`, `lineart_anime` and `lineart_coarse` the model paints the lines themselves
- **Qwen-Image 2.1 Turbo**: 8 steps with a Shift of 1.9. The Shift of this model is an exponent: a much higher one makes blurry pictures
- **Z-Image Turbo**: a Shift of 3 gives brighter pictures and cleaner inpainting with a control than 9
- **MOSS-Image**: the control LoRAs work together with few-step LoRAs, on the Base model and on finetunes
- **Krea 2**: both files work on Turbo, on Raw and on finetunes, and can be used together
- **Control Mode** has no effect on these ControlNets; the message under the picture says so when it is set
- Two units with different controls add up, and each one takes its own time
- Pictures made in tiles (MultiDiffusion) are not supported: the ControlNet is left out, and the message under the picture says so

## 📖 Wiki

The **[wiki](https://github.com/eduardoabreu81/sd-forge-controlnet-plus/wiki)** has a page per model with its files and settings, inpainting, a gallery with the prompts, and what each message means.

## 🙏 Credits

- **[alibaba-pai](https://huggingface.co/alibaba-pai)** - the Qwen-Image 2.1 (Qwen Research License) and Z-Image (Apache 2.0) ControlNets
- **[thedeoxen](https://huggingface.co/thedeoxen)** - the MOSS-Image and Krea 2 pose control LoRAs
- **[Patil](https://huggingface.co/Patil)** - the Krea 2 depth ControlNet
- **[ostris](https://github.com/ostris/comfyui-krea2-ostris-edit)** - the Krea 2 edit format, ported from these nodes
- **[ComfyUI](https://github.com/Comfy-Org/ComfyUI)** - the implementation the Qwen-Image 2.1, Z-Image and MOSS-Image ones are ported from
- **[Haoming02](https://github.com/Haoming02)** - Forge Neo

The control files are not part of this extension; each one has its own license on its page.

---

## 📜 License

AGPL-3.0 - see [LICENSE](LICENSE) and [NOTICE](NOTICE)

---

<div align="center">

Made with ❤️ for the Stable Diffusion community

**[📖 Wiki](https://github.com/eduardoabreu81/sd-forge-controlnet-plus/wiki)** • **[Report Bug](https://github.com/eduardoabreu81/sd-forge-controlnet-plus/issues)** • **[Request Feature](https://github.com/eduardoabreu81/sd-forge-controlnet-plus/issues)** • **[☕ Ko-fi](https://ko-fi.com/eduardoabreu81)**

<sub>More Forge Neo extensions at <a href="https://eduardoabreu81.github.io/">eduardoabreu81.github.io</a></sub>

</div>
