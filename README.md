<!-- SECOURSES:START -->
<div align="center">

# ControlNet for Automatic1111 Web UI on RTX 5000 GPUs

**The ControlNet extension that the SECourses Automatic1111 installer uses, adjusted for current GPUs and libraries, with an optional download of all ControlNet models.**

<a href="https://www.patreon.com/posts/86307255"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Automatic1111 SD Web UI 1-Click Installer: SDXL, ControlNet, xFormers"></a>
<a href="https://furkangozukara.com/apps/automatic1111-sd-web-ui-1-click-installer-sdxl-controlnet-xformers/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=vhqqmkTBMlU"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This repository is made to be only used by SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Automatic1111 SD Web UI 1-Click Installer: SDXL, ControlNet, xFormers](https://www.patreon.com/posts/86307255)**
>
> Not a member, or want to use this repository in another way? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [Mikubill/sd-webui-controlnet](https://github.com/Mikubill/sd-webui-controlnet)

ControlNet guides Stable Diffusion with a pose, a depth map, a sketch or the edges of a picture. The extension for the Automatic1111 Web UI was created by Mikubill, and this copy carries small SECourses changes for new graphics cards.

You do not need to add it by hand. The SECourses installer sets up Automatic1111 with ControlNet, ADetailer, Deforum and xFormers on Windows, RunPod and Massed Compute.

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=vhqqmkTBMlU"><img src="https://img.youtube.com/vi/vhqqmkTBMlU/maxresdefault.jpg" width="100%" alt="Turn Sketches Into Finished Art With ControlNet in Automatic1111: Full 2023 Stable Diffusion Guide"></a><br><a href="https://www.youtube.com/watch?v=vhqqmkTBMlU"><b>Turn Sketches Into Finished Art With ControlNet in Automatic1111: Full 2023 Stable Diffusion Guide</b></a><br><a href="https://furkangozukara.com/videos/sketches-into-epic-art-with-1-click-a-guide-to-stable-diffusion/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=3E5fhFQUVLo"><img src="https://img.youtube.com/vi/3E5fhFQUVLo/maxresdefault.jpg" width="100%" alt="Scannable QR Code Art, Object Removal and Outpainting: Stable Diffusion ControlNet 1.1 Guide (2023)"></a><br><a href="https://www.youtube.com/watch?v=3E5fhFQUVLo"><b>Scannable QR Code Art, Object Removal and Outpainting: Stable Diffusion ControlNet 1.1 Guide (2023)</b></a><br><a href="https://furkangozukara.com/videos/scannable-qr-code-art-object-removal-and-outpainting-stable-diffusion/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=8Qf4x3-DFf4"><img src="https://img.youtube.com/vi/8Qf4x3-DFf4/maxresdefault.jpg" width="100%" alt="No GPU? Run Automatic1111 and Every ControlNet Model on a Cheap RunPod Cloud GPU (2024)"></a><br><a href="https://www.youtube.com/watch?v=8Qf4x3-DFf4"><b>No GPU? Run Automatic1111 and Every ControlNet Model on a Cheap RunPod Cloud GPU (2024)</b></a><br><a href="https://furkangozukara.com/videos/no-gpu-run-automatic1111-and-every-controlnet-model-on-a-cheap-runpod/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=iFRdrRyAQdQ"><img src="https://img.youtube.com/vi/iFRdrRyAQdQ/maxresdefault.jpg" width="100%" alt="Pose AI Characters the Way You Want: ControlNet OpenPose Editor for Stable Diffusion (2023)"></a><br><a href="https://www.youtube.com/watch?v=iFRdrRyAQdQ"><b>Pose AI Characters the Way You Want: ControlNet OpenPose Editor for Stable Diffusion (2023)</b></a><br><a href="https://furkangozukara.com/videos/fantastic-new-controlnet-openpose-editor-extension-image-mixing/">Chapters, notes and transcript</a></td>
</tr>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=tXaQAkOgezQ"><img src="https://img.youtube.com/vi/tXaQAkOgezQ/maxresdefault.jpg" width="100%" alt="Copy the Style of One Image Onto Another With Stable Diffusion: ControlNet Style Transfer (2023)"></a><br><a href="https://www.youtube.com/watch?v=tXaQAkOgezQ"><b>Copy the Style of One Image Onto Another With Stable Diffusion: ControlNet Style Transfer (2023)</b></a><br><a href="https://furkangozukara.com/videos/new-style-transfer-extension-controlnet-of-automatic1111-stable/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=ot5GkaxHPzk"><img src="https://img.youtube.com/vi/ot5GkaxHPzk/maxresdefault.jpg" width="100%" alt="Generative Fill for Free in Stable Diffusion: Mask Part of a Photo and ControlNet Fills It (2023)"></a><br><a href="https://www.youtube.com/watch?v=ot5GkaxHPzk"><b>Generative Fill for Free in Stable Diffusion: Mask Part of a Photo and ControlNet Fills It (2023)</b></a><br><a href="https://furkangozukara.com/videos/stable-diffusion-now-has-the-photoshop-generative-fill-feature-with/">Chapters, notes and transcript</a></td>
</tr>
</table>

<details><summary><b>More related videos (1)</b></summary>

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=C_mJI4U23nQ"><img src="https://img.youtube.com/vi/C_mJI4U23nQ/maxresdefault.jpg" width="100%" alt="Make Epic 3D Text Art From Plain Text With Stable Diffusion ControlNet (Free, 2023)"></a><br><a href="https://www.youtube.com/watch?v=C_mJI4U23nQ"><b>Make Epic 3D Text Art From Plain Text With Stable Diffusion ControlNet (Free, 2023)</b></a><br><a href="https://furkangozukara.com/videos/generate-text-arts-fantastic-logos-by-using-controlnet-stable/">Chapters, notes and transcript</a></td>
</tr>
</table>

</details>

## 📖 Guides on furkangozukara.com

- [Automatic1111 SD Web UI 1-Click Installer: SDXL, ControlNet, xFormers](https://furkangozukara.com/apps/automatic1111-sd-web-ui-1-click-installer-sdxl-controlnet-xformers/): Automatic1111 SD Web UI 1-click installer V13 for Windows, RunPod and Massed Compute with ADetailer, ControlNet, Deforum and xFormers, tested on an RTX 5090.
- [Stable Diffusion Tutorials, Automatic1111 Web UI & Google Colab Guides, DreamBooth, Textual Inversion / Embedding, LoRA, AI Upscaling, Video to Anime](https://furkangozukara.com/playlists/stable-diffusion-tutorials-automatic1111-web-ui-google-colab-guides/): Stable Diffusion Tutorials - Automatic1111 and Google Colab Guides - DreamBooth Training - Textual Inversion - Text Embedding - LoRA Training - AI Upscaling -.
- [Z-Image Turbo Tutorial: LoRA Training, ControlNet Union & Presets](https://furkangozukara.com/apps/z-image-turbo-tutorial-lora-training-controlnet-union-presets/): Z-Image Turbo step by step: generate with ready SwarmUI presets, add Fun ControlNet Union and train LoRAs with Ostris AI Toolkit on GPUs from 6 GB.
- [AI Image Generation and Editing Apps](https://furkangozukara.com/topics/ai-image/): Text-to-image and image editing apps and guides: Qwen Image, FLUX, HiDream, SANA, Forge, Automatic1111, InstantID, IC-Light, background removal and more.

## 🧩 Related SECourses apps and posts

- **[Stable Diffusion WebUI Forge NEO: 1-Click Installer for Windows & Cloud](https://www.patreon.com/posts/138694680)**: Forge NEO is the up-to-date, maintained Forge Web UI; the installer sets it up with Torch 2.13.0, CUDA 13 and precompiled xFormers and Flash Attention. ([guide](https://furkangozukara.com/apps/stable-diffusion-webui-forge-neo-1-click-installer-for-windows-cloud/))
- **[Stable Diffusion WebUI Forge Classic: 1-Click Maintained Automatic1111](https://www.patreon.com/posts/138680643)**: Forge Classic is the up-to-date, maintained Automatic1111 Web UI; its smart launcher adds GPU-specific optimization flags automatically. ([guide](https://furkangozukara.com/apps/stable-diffusion-webui-forge-classic-1-click-maintained-automatic1111/))
- **[Automatic1111 SD Web UI Free Kaggle Notebook: SDXL & ControlNet](https://www.patreon.com/posts/88714330)**: Automatic1111 SD Web UI notebook that lets you run it on a free Kaggle account like on your own PC, with SDXL, ControlNet, Reactor and ADetailer support. ([guide](https://furkangozukara.com/apps/automatic1111-sd-web-ui-free-kaggle-notebook-sdxl-controlnet/))

## ❓ Questions and answers

**How do I install ControlNet in Automatic1111?**

Run the [Automatic1111 installer from Patreon](https://www.patreon.com/posts/86307255), then start `Windows_Optional_Download_ControlNet_Models.bat` to get the models.

**Where do ControlNet models go?**

Into the folder `stable-diffusion-webui/extensions/sd-webui-controlnet/models`.

**Does Automatic1111 work on RTX 5000 cards?**

Yes. The SECourses version uses newer PyTorch, CUDA and xFormers builds and was tested on an RTX 5090.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

---

<!-- SECOURSES:END -->

# 1 Click Installer for Automatic1111 SD Web UI, SDXL, ControlNet, All ControlNet Models, Full xFormers and Latest Libraries Support for RTX 5000 Series GPUs and All Other GPUs With Torch 2.8 and CUDA 12.9

## https://www.patreon.com/posts/86307255

## This repo is only made for SECourses Patreon Members use Above Link to Install

[Patreon exclusive posts index](https://github.com/FurkanGozukara/Stable-Diffusion/blob/main/Patreon-Posts-Index.md) *to find our scripts easily,* [Patreon scripts updates history](https://github.com/FurkanGozukara/Stable-Diffusion/blob/main/Generative-AI-Updates-And-News.md) *to see which updates arrived to which scripts and amazing* [Patreon special generative scripts list](https://github.com/FurkanGozukara/Stable-Diffusion/blob/main/Amazing-Generative-AI-Scripts.md) *that you can use in any of your task.*

*Join discord to get help, chat, discuss and also tell me your discord username to get your special rank :* [SECourses Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388)

*Please also Star, Watch and Fork our* [Stable Diffusion & Generative AI](https://github.com/FurkanGozukara/Stable-Diffusion) *GitHub repository and join our* [Reddit subreddit](https://www.reddit.com/r/SECourses/) *and follow me on* [LinkedIn](https://www.linkedin.com/in/furkangozukara/) *(my real profile)*

**=======**

Latest installer zip file : https://www.patreon.com/posts/86307255

*   I have forked the official and latest version of Automatic1111 : [https://github.com/AUTOMATIC1111/stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui)
    *   ADetailer : [https://github.com/Bing-su/adetailer](https://github.com/Bing-su/adetailer)
    *   ControlNet : [https://github.com/lllyasviel/ControlNet](https://github.com/lllyasviel/ControlNet)
    *   Installation process is now way faster than before
*   Automatic1111 is very old but there is still people demanding and using it so here it is
    *   But I would recommend still up-to-date developed NEO
        *   Classic : [https://www.patreon.com/posts/138680643](https://www.patreon.com/posts/138680643)
        *   Forge Web UI NEO : [https://www.patreon.com/posts/138694680](https://www.patreon.com/posts/138694680)
*   Then modified all of them with minimal amount to make them work with latest GPUs and xFormers
    *   Now our installer and apps supports starting from RTX 1000 series to RTX 5000 series including cloud GPUs like H100, B200, RTX PRO 6000 etc
    *   Making them work with newest libraries were so hard but now we are using Torch 2.8, CUDA 12.9, xFormers 0.33
*   The installer will install ADetailer and ControlNet by default but you have to download ControlNet models manually or run Windows_Optional_Download_ControlNet_Models.bat file after install
*   Default Sampler set to UniPc and default steps count set to 40
*   Tested on RTX 5090 and works perfect and amazingly fast with xFormers
*   The app will start with xFormers by default both on Linux (MassedCompute and RunPod) and Windows
    *   On MassedCompute and RunPod it will also auto start with Gradio live share to access from your computer
*   Put Stable Diffusion models into stable-diffusion-webui\models\Stable-diffusion
*   ControlNet models into stable-diffusion-webui\extensions\sd-webui-controlnet\models
*   The app won't download any model like before when you first time start and you can start the app without loading any model - this was not possible before i fixed both

### **Windows Requirements**

*   Python 3.10, FFmpeg, CUDA 12.9, cuDNN 9.12 , C++ tools and Git
*   If it doesn't work make sure to below tutorial and install everything exactly as shown in this below tutorial
*   [https://youtu.be/DrhUHnYfwC0](https://youtu.be/DrhUHnYfwC0)

### **How To Install and Use:**

### **Windows:**

*   Just run Windows_Install_or_Update.bat
*   Then run Windows_Start_Automatic1111_Web_UI.bat

### **Massed Compute (Recommend Cloud) :**

*   Please register via this link : [https://vm.massedcompute.com/signup?linkId=lp_034338&sourceId=secourses&tenantId=massed-compute](https://vm.massedcompute.com/signup?linkId=lp_034338&sourceId=secourses&tenantId=massed-compute)
    *   Use our coupon SECourses
    *   Our coupon works on all GPUs now
        *   RTX 6000 PRO has amazing price and speed but you can use like RTX A6000 ADA or L40S as well
        *   Full details here : [https://www.patreon.com/posts/26671823](https://www.patreon.com/posts/26671823)
    *   Then select our image SECourses from Creator dropdown
    *   Then follow Massed_Compute_Instructions_READ.txt
    *   Same as my any other Massed Compute installer script
    *   Example tutorial for learn how to install and use Massed Compute
        *   (Starts at 12:58) : [https://youtu.be/KW-MHmoNcqo?si=G1WbG-Qw4ujWvOtG&t=778](https://youtu.be/KW-MHmoNcqo?si=G1WbG-Qw4ujWvOtG&t=778)

### **RunPod (Cloud):**

*   Please register via this link : [https://get.runpod.io/955rkuppqv4h](https://get.runpod.io/955rkuppqv4h)
    *   Then follow Runpod_Instructions_READ.txt
    *   Same as my any other RunPod installer script
    *   Use the template written in Runpod_Instructions_READ.txt file
    *   Example tutorial for learn how to install and use RunPod
        *   (starts at 22:03) : [https://youtu.be/KW-MHmoNcqo?si=QN8X8Sjn13ZYu-EU&t=1323](https://youtu.be/KW-MHmoNcqo?si=QN8X8Sjn13ZYu-EU&t=1323)


<img width="3840" height="5043" alt="screencapture-127-0-0-1-7860-2025-11-27-00_41_48" src="https://github.com/user-attachments/assets/c0d940d9-a45b-4f18-a703-12b51cd85c85" />

<img width="3842" height="4524" alt="screencapture-127-0-0-1-7860-2025-11-27-02_14_26" src="https://github.com/user-attachments/assets/4cdf18da-4c05-4c9e-9434-9de24724996a" />

<img width="1776" height="1048" alt="modelss" src="https://github.com/user-attachments/assets/a5c1de27-9d67-435d-b579-865c711ca1c4" />

<img width="2000" height="2064" alt="supported" src="https://github.com/user-attachments/assets/684655a5-86b3-4bef-bff9-e02dd16eaf2d" />


