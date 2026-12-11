# 猫娘生成器

本地跑的 SDXL 出图客户端，Tkinter 单文件界面，不需要联网、不需要 ComfyUI、不需要在目标机器上装 Python。开箱即用，双击 exe 就能画。

底模用 **HolyMix / Illustrious**（SDXL），运行时自动检测显卡后端：NVIDIA 走 CUDA，AMD / Intel 走 DirectML，都没有就退回 CPU（会慢很多）。界面上能手动切换设备。

![界面预览](docs/界面预览.png)

---

## 功能

- **模型**：任意 SDXL 单文件 `.safetensors` / `.ckpt`，点「选择」挑底座或放进 `models\` 自动识别。
- **采样**：Euler a / Euler / DPM++ 2M 等常用采样器，步数、CFG、宽高都可调，另有常用尺寸预设（1:1 / 3:2 / 2:3 / 16:9 …）。
- **生成数量**：位于「尺寸预设」和「种子」之间，可填 1～100 张，默认 1 张。批量时每张单独存盘，固定种子时种子依次 +1；中途可点「停止」提前结束。
- **种子**：-1 为随机；批量出图时每张的种子会写进文件名，方便复现。
- **提示词**：正/负提示词框，一键加质量词、一键清空；出图参数（含提示词）随 `settings.json` 保存，下次打开接着用。
- **LoRA 仓库**：添加 LoRA 时把文件复制到软件目录的 `Loras\`（源文件绝对不动），列表只扫描这个文件夹。每条前面是**真正的复选框**，勾上即启用；右键条目出菜单：启用 / 禁用、重命名…、设置权重…、删除，单击界面其他空白处菜单自动收起；双击条目打开「助记词」窗口，记触发词、画风、注意事项，关窗自动保存。助记词只影响界面显示，不写回 LoRA 文件。
- **输出**：图片存到软件目录 `output\`，一键打开输出目录。

## 直接使用（不装 Python）

到 Releases 下载对应显卡的压缩包，解压后双击 `猫娘生成器.exe`：

- `AMD版`：AMD / Intel 显卡（DirectML），兼容全系 AMD 独显与核显；
- `NVIDIA版`：NVIDIA 显卡（CUDA 12.1）。

首次使用把 SDXL 底模放进 `models\`，LoRA 放进 `Loras\`（或用界面里的「添加…」从硬盘任意位置选，程序会复制一份进来）。

## 从源码运行

```powershell
python -m venv .venv
.venv\Scripts\activate

# AMD / Intel
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
pip install torch-directml

# 或 NVIDIA
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

pip install diffusers==0.31.0 transformers==4.46.3 safetensors peft Pillow psutil PyYAML

python app.py
```

源码运行时的 `settings.json`、`Loras\`、`models\`、`output\` 都在 `app.py` 同级目录。

## 打包成 exe

`tools/build_pyinstaller.py` 只是给 PyInstaller 加了一层复制失败时的诊断输出（直接跑 pyinstaller 偶尔会在 `_internal` 里报 `PermissionError`）。在仓库根目录执行：

```powershell
# AMD 版
python tools/build_pyinstaller.py --noconfirm --workpath build_amd --distpath dist_amd "猫娘生成器-amd.spec"

# NVIDIA 版（换到装了 CUDA 版 torch 的环境里跑）
python tools/build_pyinstaller.py --noconfirm --workpath build_cuda --distpath dist_cuda "猫娘生成器-cuda.spec"
```

产物在 `dist_amd\猫娘生成器\` / `dist_cuda\猫娘生成器\`。把整个文件夹拷给用户即可，`_internal` 不能拆。

## 目录结构

```
app.py                     主程序（单文件 ~1900 行，全部界面与推理逻辑）
resources/icon.ico         图标
resources/sdxl_config/     出图相关配置
猫娘生成器-amd.spec        AMD/DirectML 打包配置
猫娘生成器-cuda.spec       NVIDIA/CUDA 打包配置
tools/build_pyinstaller.py 打包入口
settings.example.json      设置文件示例
docs/使用说明.txt          面向用户的完整说明（安装、参数、LoRA、常见问题）
docs/兼容性说明.txt        显卡/驱动/系统兼容性
docs/参考提示词.txt        示例提示词
docs/界面预览.png          界面截图
models/                    SDXL 底模（不入库）
Loras/                     LoRA 仓库（不入库）
output/                    出图目录（不入库）
```

## 兼容性

- 系统：Windows 10 / 11 64 位。
- NVIDIA：GTX 10 系及以上，装好显卡驱动即可（CUDA 12.1 运行库随包）。
- AMD / Intel：DirectML 走 WDDM 驱动，RDNA / Vega / 核显均可，显存建议 8GB 以上；显存不足会自动回退到 CPU 分块加载，速度会明显下降。
- 分辨率：SDXL 原生 1024×1024 附近，1216×832、832×1216 最稳。

更细的兼容性说明见 [docs/兼容性说明.txt](docs/兼容性说明.txt)。

## 常见问题

**双击没反应 / 一闪就退**
先看 LoRA 条目前的复选框有没有打勾、权重是不是太低；再看 `output\` 里有没有图。带控制台的启动方式：`cd` 到程序目录后 `.\猫娘生成器.exe`（会弹出错误窗口）。

**报 `layer ... alpha not supported`**
老版本 LoRA 的 alpha 张量格式问题，v1.4 起程序会在复制进 `Loras\` 时自动修补；如果是从旧版本升级，把这个 LoRA 删掉重新「添加…」一次即可。

**出图全黑 / 崩在 VAEDecode**
底模不是 SDXL，或分辨率远超 1024 导致显存爆掉。换 SDXL 底模、降分辨率或减少生成数量。

**双击 LoRA 怎么不弹改权重的框了**
v1.7 起双击改为打开「助记词」文本框；改权重请右键条目选「设置权重…」，或选中后点「设权重」。

## 版本

当前 v1.10。完整版本记录见 [docs/使用说明.txt](docs/使用说明.txt) 末尾。

## 许可

MIT，见 [LICENSE](LICENSE)。底模、LoRA 各自遵循其原作者协议，不在本仓库分发。
