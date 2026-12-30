# 猫娘生成器

**面向 Windows 的本地 AI 图像生成工具，基于 SDXL 模型与 Diffusers 推理框架构建。** 提供直观的桌面操作界面，将模型加载、参数配置、LoRA 管理与图像生成整合在同一工作流中，帮助用户高效完成角色设计与图像创作。

软件支持 NVIDIA（CUDA）以及 AMD / Intel（DirectML）运行方案，可在本机完成模型推理与图片生成，无需将提示词、参考图片或生成结果上传至云端。用户无需手动配置 Python 环境，即可通过安装包部署并使用；同时保留采样器、生成步数、CFG、分辨率、随机种子等进阶参数，兼顾易用性与可控性。

**v2.12 起内置 LoRA 训练器**：除了使用现成的 LoRA，也可以直接在软件里训练属于自己的角色或画风 LoRA。点击 LoRA 区域标题右侧的橙色「训练Lora」按钮即可打开训练器，支持训练集导入与拖放、自动分桶、WD14 自动标注、参数配置、训练进度与 Loss 曲线、暂停 / 继续 / 停止训练以及导出 `.safetensors`，无需另外安装训练工具；训练完成后把 `outputs\` 里的成品添加到 `Loras\`，就能在主界面勾选用于出图。

![界面预览](docs/界面预览-v2.12.png)

---

## 软件的目的

AI 绘画的门槛从来不在「显卡够不够」，而在「要学的东西太多」：ComfyUI 的节点连线、WebUI 的一屏参数、LoRA 放哪、模型下哪个、报错怎么看。对只是想画自己角色的人来说，这些全是干扰。

这个软件只做一件事：**把「我想要这个角色」变成一张图，中间没有学习成本。**

所以界面里的东西都按新手会踩的坑重新排过：模型缺了会告诉你缺什么、LoRA 是真正的复选框勾一下就生效、画完的图直接进 `output` 文件夹、参数全部有可用的默认值，不清空也能直接出图。

## 三步出图

1. **下载安装包**。到 [Releases](https://github.com/Chief-Disciple-linen/neko-generator/releases/latest) 按显卡下：NVIDIA 用 `neko-generator-NVIDIA-v2.12.setup.exe`（猫娘生成器 NVIDIA版），AMD / Intel 用 `neko-generator-AMD-v2.12.setup.exe`（猫娘生成器 AMD版）。双击安装，装到当前用户目录，不需要管理员权限。
2. **放一个模型**。把一个 SDXL 底模（`.safetensors`）放进安装目录的 `models\` 文件夹，软件会自动认出来；也可以在软件左栏顶部「模型选择」下方的模型框右侧点「选择」直接指定（默认「检查点模式」，选单文件即可）。手里是分开的 UNet / CLIP / VAE 文件时，把「模型选择」切到「传统模式」，三行分别选择就行；想拿一张现成图片改画，可以切到「图生图模式」。
3. **写描述，点生成**。在「正面提示词」框里用英文关键词描述画面，比如 `1girl, cat ears, green hair, white shirt, sitting, indoors`，然后点「生成」。图会存进 `output\`。

新手只需要动三个地方：**正面提示词、生成数量、生成按钮**。其余参数保持默认就能出不错的图，等你熟悉了再调。

提示词不会写？框里自带一套可用的默认描述，点「+ 质量词」能补上画质相关的标签，`docs/参考提示词.txt` 里也有例句；直接改里面的角色特征（发色、衣服、姿势、场景）就能画出不同的角色。

## 熟悉之后再用的功能

- **模型选择（v1.12 起三种模式）**：左栏顶部「模型选择」下拉切换。
  - **检查点模式（默认）**：任意 SDXL 单文件 `.safetensors` / `.ckpt`，点「选择」挑底座，或放进 `models\` 自动识别；老版本的设置升级后自动保持这个模式。
  - **传统模式**：模型(UNet)、CLIP、VAE 三个文件分别点「选择」指定，程序按内置的 SDXL 结构自动拼成完整管线。CLIP 可一次多选 `clip_l` + `clip_g` 两个文件，也可选一个合并的 CLIP 文件；兼容 SDXL 原版权重格式（含 ComfyUI 拆出来的 `diffusion_model.*` 等）和 diffusers 格式（`save_pretrained` 导出的那种）。三份路径记在 `settings.json`，切来切去不丢；漏选哪一项会明确提示。同种子对比验证过，出图效果与整合检查点一致。
  - **图生图模式（v1.12 新增）**：沿用检查点模型，选一张参考图 + 调「重绘幅度」（0.05～1.00，默认 0.65）就能在原图基础上改画。选好参考图后宽高自动按图片比例匹配；参考图等比放大后居中裁剪不拉伸；步数 × 重绘幅度 = 实际去噪步数。图生图用的模型、LoRA、生成数量、固定种子与其他模式共用；参考图路径和重绘幅度记在 `settings.json`，出图元信息多出 `Denoising strength` 与 `Init image`。
- **采样**：Euler a / Euler / DPM++ 2M 等 7 种常用采样器，步数、CFG、宽高可调，附常用尺寸预设（1:1 / 3:2 / 2:3 / 16:9 / 9:16）。只支持 SDXL 架构底模，换成 SD1.5 等其他架构会报错。
- **生成数量**：在「尺寸预设」和「种子」之间，可填 1～100 张，默认 1 张。批量时每张单独存盘，固定种子时种子依次 +1；中途能点「停止」提前结束。
- **种子**：-1 为随机；批量出图时每张的种子写进文件名，方便复现同一张图。
- **LoRA 仓库（v1.4 起）**：添加 LoRA 时程序把文件复制进软件目录的 `Loras\`（源文件绝对不动），列表只扫这个文件夹。每条前面是**真正的复选框**，勾上即启用；右键条目出菜单：启用 / 禁用、重命名…、设置权重…、删除，点界面其他空白处菜单自动收起；双击条目打开「助记词」窗口，记触发词、画风、注意事项，关窗自动保存。
- **内置 LoRA 训练器（v2.12 新增）**：LoRA 标题右侧的橙色「训练Lora」按钮会打开独立训练器窗口，把 `D:\Lora训练器` 的全部功能整合了进来——批量导入/拖放训练图片并自动分桶、WD14 自动标注与触发词/类别词设置、SDXL / SD1.5 底模识别、训练参数（rank / alpha / 学习率 / epoch / batch / 分辨率等）、开始 / 暂停 / 继续 / 停止并保存中断进度的 LoRA、实时 Loss 曲线与训练日志、导出 `.safetensors`。训练数据默认保存在程序目录的 `Lora训练器\` 文件夹（`pictures\` 训练集、`outputs\` 训练输出、`cache\` 缓存）；训练完成后把 `outputs\` 里的成品复制到 `Loras\`，回到主界面勾选就能用于出图。训练器使用橙色小狗头像图标，主界面和训练器可同时独立使用。
- **参数保存**：提示词、尺寸、步数等随 `settings.json` 保存，下次打开接着用。

## 两个版本的区别

同一个界面、同一套代码，只是推理后端不同，按显卡选安装包：

| 安装包 | 适用显卡 | 后端 | 体积 |
| --- | --- | --- | --- |
| `neko-generator-AMD-v2.12.setup.exe`<br>（猫娘生成器 AMD版） | AMD 全系独显 / 核显、Intel 核显 | DirectML（WDDM 驱动，无需装 CUDA） | 约 480 MB |
| `neko-generator-NVIDIA-v2.12.setup.exe`<br>（猫娘生成器 NVIDIA版） | GTX 10 系及以上 | CUDA 12.1（运行库随包） | 约 1.59 GB |

装完开始菜单里叫「猫娘生成器 AMD版 / NVIDIA版」，控制面板里能正常卸载；卸载不会删掉 `models\`、`Loras\`、`output\`、`Lora训练器\` 里的东西。附件名用英文是因为 GitHub 会丢掉 Release 附件名里的中文，本地打出来的安装包仍是中文名。

显存建议 8GB 以上；NVIDIA 后端会自动启用 CPU 卸载，并开启 VAE 分片/分块解码，显存不足时出图会自动按 0.75 逐级降低尺寸重试；也可以在右上角「运行设备」手动切换到 CPU 模式（能出图，但会明显变慢）。系统要求 Windows 10 / 11 64 位。

## 从源码运行

```powershell
python -m venv .venv
.venv\Scripts\activate

# AMD / Intel
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install torch-directml

# 或 NVIDIA
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

pip install diffusers==0.31.0 transformers==4.46.3 safetensors peft Pillow psutil PyYAML accelerate onnxruntime tkinterdnd2

python app.py
```

源码运行时 `settings.json`、`Loras\`、`models\`、`output\` 都在 `app.py` 同级目录，首次启动会自动建好可写的目录。

## 自己打包成 exe

`tools/build_pyinstaller.py` 只是给 PyInstaller 包了一层复制失败时的诊断输出（直接跑 pyinstaller 偶尔会在 `_internal` 里报 `PermissionError`）。在仓库根目录执行：

```powershell
# AMD 版
python tools/build_pyinstaller.py --noconfirm --workpath build_amd --distpath dist_amd "猫娘生成器-amd.spec"

# NVIDIA 版（换到装了 CUDA 版 torch 的环境里跑）
python tools/build_pyinstaller.py --noconfirm --workpath build_cuda --distpath dist_cuda "猫娘生成器-cuda.spec"
```

产物在 `dist_amd\猫娘生成器\` / `dist_cuda\猫娘生成器\`。把整个文件夹拷给别人即可，`_internal` 不能拆开或删除。

## 自己打安装包（.setup.exe）

装好 [Inno Setup 6](https://jrsoftware.org/isdl.php)，先打完上面两个 dist，再在仓库根目录执行：

```powershell
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" "installer\猫娘生成器-amd.setup.iss"
& "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" "installer\猫娘生成器-nvidia.setup.iss"
```

产物在 `release\`：`猫娘生成器AMD版.setup.exe`、`猫娘生成器NVIDIA版.setup.exe`。安装到当前用户目录（无需管理员权限），自动建好 `models\`、`Loras\`、`output\`，带开始菜单和可选桌面快捷方式，控制面板可正常卸载；卸载不会删 `models\`、`Loras\`、`output\` 里的内容。

## 目录结构

```
app.py                     主程序（单文件 ~2700 行，界面与推理逻辑都在里面）
lora_trainer_ui.py         内置 LoRA 训练器界面（由原 Lora 训练器整合）
trainer.py                 LoRA 训练引擎
captioner.py               WD14 自动标注
common.py                  LoRA 训练器公共函数（分桶、路径、元数据）
resources/icon.ico         软件图标（16～256 多尺寸）
resources/avatar.png       界面左上角高清头像（1024×1024）
resources/trainer_icon.*   LoRA 训练器橙色小狗图标（png + ico）
resources/sdxl_config/     离线 SDXL 配置（tokenizer 词表、各子模型 config）
resources/sd15_config/     离线 SD1.5 配置（训练器识别 SD1.5 底模用）
models/wd14_tagger/        内置 WD14 自动标注模型（不上传仓库，本地打包用，约 360 MB）
猫娘生成器-amd.spec        AMD/DirectML 打包配置
猫娘生成器-cuda.spec       NVIDIA/CUDA 打包配置
tools/build_pyinstaller.py 打包入口
installer/*.iss            两个安装包脚本（Inno Setup 6）
settings.example.json      设置文件示例
docs/使用说明.txt          面向 AMD 版的完整说明（安装、参数、LoRA、常见问题）
docs/使用说明-NVIDIA版.txt 面向 NVIDIA 版的完整说明（CUDA 驱动要求、设备选择等）
docs/兼容性说明.txt        显卡/驱动/系统兼容性
docs/参考提示词.txt        示例提示词
docs/界面预览.png          界面截图（检查点模式）
docs/界面预览-传统模式.png  界面截图（传统模式：模型 / CLIP / VAE 分别选择）
docs/界面预览-图生图模式.png 界面截图（图生图模式：参考图 + 重绘幅度）
models/                    SDXL 底模（不入库）
Loras/                     LoRA 仓库（不入库）
output/                    出图目录（不入库）
Lora训练器/                内置 LoRA 训练器数据（训练集 / 缓存 / 训练输出，不入库）
```

更细的兼容性说明见 [docs/兼容性说明.txt](docs/兼容性说明.txt)。

## 常见问题

**双击程序没反应 / 一闪就退**
先确认下对了版本：NVIDIA 显卡用 NVIDIA版，AMD / Intel 显卡用 AMD版，并更新显卡驱动；再看 `output\` 里有没有图。想看具体报错，就在程序目录开一个命令行窗口，执行 `.\猫娘生成器.exe`，错误信息会显示出来（源码运行则是 `python app.py`）。

**报 `layer ... alpha not supported`**
老版本 LoRA 的 alpha 张量格式问题，v1.4 起程序会在复制进 `Loras\` 时自动修补；从旧版本升级上来的，把这个 LoRA 删掉重新「添加…」一次即可。

**出图全黑 / 崩在 VAEDecode**
底模不是 SDXL，或分辨率远超 1024 导致显存爆掉。换 SDXL 底模、降分辨率或减少生成数量。

**双击 LoRA 怎么不弹改权重的框了**
v1.7 起双击改为打开「助记词」文本框；改权重请右键条目选「设置权重…」，或选中后点「设权重」。

**提示词写中文行不行**
不行，SDXL 只认英文标签。用逗号分隔的短词，越靠前权重越高。

## 版本

当前 v2.12，GitHub Releases 已提供 AMD / NVIDIA 两版安装包。完整版本记录见 [docs/使用说明.txt](docs/使用说明.txt) 末尾。

## 许可

MIT，见 [LICENSE](LICENSE)。底模、LoRA 各自遵循原作者协议，不在本仓库分发，请自行下载并遵守其授权。
