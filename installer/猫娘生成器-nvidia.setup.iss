; 猫娘生成器 NVIDIA版 安装包脚本（Inno Setup 6）
; 用法：先按 README 打包出 dist_cuda\猫娘生成器\ ，再在仓库根目录执行
;   "C:\Program Files (x86)\Inno Setup 6\ISCC.exe" "installer\猫娘生成器-nvidia.setup.iss"
; 产物：release\猫娘生成器NVIDIA版.setup.exe

#define AppName "猫娘生成器 NVIDIA版"
#define AppShort "猫娘生成器NVIDIA版"
#define AppVer "2.12"
#define AppPublisher "首席门徒林恩"
#define AppURL "https://github.com/Chief-Disciple-linen/neko-generator"

[Setup]
AppId={{A47E2C19-6B3D-45F8-9C2A-7D1E5F804B62}
AppName={#AppName}
AppVersion={#AppVer}
AppVerName={#AppName} {#AppVer}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}/releases
DefaultDirName={autopf}\{#AppShort}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\release
OutputBaseFilename={#AppShort}.setup
SetupIconFile=..\resources\icon.ico
UninstallDisplayIcon={app}\猫娘生成器.exe
UninstallDisplayName={#AppName} {#AppVer}
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
AllowNoIcons=yes

[Languages]
Name: "chinesesimplified"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "创建桌面快捷方式"; GroupDescription: "附加任务:"

[Dirs]
Name: "{app}\models"
Name: "{app}\Loras"
Name: "{app}\output"

[Files]
Source: "..\dist_cuda\猫娘生成器\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\docs\使用说明.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\兼容性说明.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\参考提示词.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\界面预览.png"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\界面预览-传统模式.png"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\docs\界面预览-图生图模式.png"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\猫娘生成器.exe"; WorkingDir: "{app}"
Name: "{group}\使用说明"; Filename: "{app}\使用说明.txt"
Name: "{group}\卸载 {#AppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\猫娘生成器.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\猫娘生成器.exe"; Description: "立即运行 {#AppName}"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent
