# -*- mode: python ; coding: utf-8 -*-
# AMD / Intel 显卡打包配置（DirectML），在仓库根目录执行：
#   python tools/build_pyinstaller.py --noconfirm --workpath build_amd --distpath dist_amd "猫娘生成器-amd.spec"
from PyInstaller.utils.hooks import collect_all

datas = [('resources', 'resources'), ('models/wd14_tagger', 'models/wd14_tagger')]
binaries = []
hiddenimports = ['safetensors.torch', 'PIL.ImageTk', 'tkinter', 'psutil', 'yaml',
                 'lora_trainer_ui', 'trainer', 'common', 'captioner',
                 'onnxruntime', 'accelerate']
for pkg in ('diffusers', 'transformers', 'torch_directml', 'peft',
            'accelerate', 'tkinterdnd2', 'onnxruntime'):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

a = Analysis(
    ['app.py'],
    pathex=['.'],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='猫娘生成器',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['resources/icon.ico'],
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='猫娘生成器',
)
