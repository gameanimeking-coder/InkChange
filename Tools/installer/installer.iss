; The installer, for Inno Setup 6.4 or newer. Build it with "Make Installer.bat" in Tools.
; The name stands here once; the app has it in mt_home.py, mt_tray.py, manga_gui.py and mt_screens.py.
#define Name "InkChange"
#ifndef Version
  #define Version "1.0"
#endif
#define Root "..\.."
; the built-in translators, one of them to choose; the same file, size and sum as in app\mtengine\builtin.py (selftest compares them)
#define ModelFile "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf"
#define ModelUrl "https://huggingface.co/HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive/resolve/main/" + ModelFile
#define ModelSize "5369246688"
#define ModelSum "05146429870f4ec4c16882f44bec29c51e4797463ad7080044a5c748cabb2486"
#define QwenFile "Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-Q6_K.gguf"
#define QwenUrl "https://huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/resolve/main/" + QwenFile
#define QwenSize "3464055136"
#define QwenSum "ba93c21300854075ab42655bc30dca82c7c6c958f511d1ec9ea2b3e750b4b75f"
#ifndef Out
  #define Out "..\..\.."
#endif

[Setup]
AppId={{7C1E3B52-6E0B-4B7D-9E53-2D8A5F0C41AB}
AppName={#Name}
AppVersion={#Version}
AppVerName={#Name} {#Version}
DefaultDirName={autopf}\{#Name}
DefaultGroupName={#Name}
; the folder is always asked for, the Start menu is a tick on the next page
DisableDirPage=no
DisableProgramGroupPage=yes
DisableWelcomePage=no
; C:\Program Files needs an administrator; who is none can install it just for himself
PrivilegesRequired=admin
PrivilegesRequiredOverridesAllowed=dialog commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
OutputDir={#Out}
OutputBaseFilename={#Name} Setup
SetupIconFile={#Root}\app\icon.ico
UninstallDisplayIcon={app}\app\icon.ico
UninstallDisplayName={#Name}
WizardStyle=modern dynamic
WizardSizePercent=110
Compression=lzma2/{#GetEnv('MT_PACK') == '' ? 'normal' : GetEnv('MT_PACK')}
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4
LZMADictionarySize=65536
CloseApplications=yes
AppMutex=
SetupLogging=yes

[Messages]
WelcomeLabel2=This will install [name] on your computer.%n%nIt translates manga on your own PC: drop in a folder, a zip or some pictures, click Translate, and the finished pages come out.%n%nIt needs a graphics card with Vulkan (nearly every one from the last ten years) and about 2 GB of space, 6 to 8 GB with a built-in translator.

[Tasks]
Name: "model"; Description: "Download a built-in translator now, from huggingface.co (the other one can be added later in the options)"; GroupDescription: "Translator:"
Name: "model\gemma"; Description: "Gemma 4 E4B, 5.4 GB"; Flags: exclusive
Name: "model\qwen"; Description: "Qwen3.5 4B, 3.5 GB"; Flags: exclusive unchecked
Name: "desktop"; Description: "Desktop icon"; GroupDescription: "Shortcuts:"
Name: "startmenu"; Description: "Start menu entry"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#Root}\app\*"; DestDir: "{app}\app"; Excludes: "\parity,\_manual,\_manual_one,\_preview_out,\selftest.py,\*_test.py,*.log,gui_settings.json,_gui_config.json,_gpt_config.json,_perf.json,glossary*.txt,replay_page*.png,__pycache__"; Flags: recursesubdirs ignoreversion
Source: "{#Root}\fonts\*"; DestDir: "{app}\fonts"; Flags: recursesubdirs ignoreversion
Source: "{#Root}\licenses\*"; DestDir: "{app}\licenses"; Flags: recursesubdirs ignoreversion
Source: "{#Root}\models\*"; DestDir: "{app}\models"; Excludes: "\translator"; Flags: recursesubdirs ignoreversion
Source: "{#Root}\runtime\*"; DestDir: "{app}\runtime"; Excludes: "\llama_before*,__pycache__"; Flags: recursesubdirs ignoreversion
Source: "{#Root}\venv\*"; DestDir: "{app}\venv"; Excludes: "\pyvenv.cfg,vulkan-1.dll"; Flags: recursesubdirs ignoreversion
Source: "{#Root}\LICENSE"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Root}\THIRD-PARTY.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#Root}\START HERE.txt"; DestDir: "{app}"; Flags: ignoreversion
Source: "installed.txt"; DestDir: "{app}"; Flags: ignoreversion
; straight into its place, checked by its sum; not again when it is there already
Source: "{#ModelUrl}"; DestDir: "{app}\models\translator"; DestName: "{#ModelFile}"; ExternalSize: {#ModelSize}; Hash: "{#ModelSum}"; Flags: external download ignoreversion; Tasks: model\gemma; Check: Wanted('{#ModelFile}', '{#ModelSize}')
Source: "{#QwenUrl}"; DestDir: "{app}\models\translator"; DestName: "{#QwenFile}"; ExternalSize: {#QwenSize}; Hash: "{#QwenSum}"; Flags: external download ignoreversion; Tasks: model\qwen; Check: Wanted('{#QwenFile}', '{#QwenSize}')

[Icons]
Name: "{autoprograms}\{#Name}"; Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: """{app}\app\manga_gui.py"""; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"; AppUserModelID: "InkChange.App"; Tasks: startmenu
Name: "{autodesktop}\{#Name}"; Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: """{app}\app\manga_gui.py"""; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"; AppUserModelID: "InkChange.App"; Tasks: desktop

[Run]
; Python is told where it lies now, and the graphics card's own file is laid beside the program: later that may be forbidden
Filename: "{cmd}"; Parameters: "/c ""{app}\app\ensure_venv.cmd"""; WorkingDir: "{app}\app"; Flags: runhidden; StatusMsg: "Setting up..."
Filename: "{app}\venv\Scripts\python.exe"; Parameters: "-X utf8 -c ""import os,sys; sys.path.insert(0, 'app'); import mt_vulkan, importlib.util as u; mt_vulkan._ensure_loader(os.path.dirname(u.find_spec('onnxruntime_ep_webgpu').origin))"""; WorkingDir: "{app}"; Flags: runhidden; StatusMsg: "Setting up..."
; Python's prepared files are made here, where the program lies: later it may not write into Program Files. Never in the source folder:
; there they hid every change from Python (2026-12-26)
Filename: "{app}\venv\Scripts\python.exe"; Parameters: "-m compileall -q app"; WorkingDir: "{app}"; Flags: runhidden; StatusMsg: "Setting up..."
Filename: "{app}\venv\Scripts\pythonw.exe"; Parameters: """{app}\app\manga_gui.py"""; WorkingDir: "{app}"; Description: "Open {#Name}"; Flags: postinstall nowait skipifsilent runasoriginaluser

[UninstallDelete]
Type: filesandordirs; Name: "{app}\models\translator"
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app"
Type: dirifempty; Name: "{app}\models"
; an update may have brought these two
Type: files; Name: "{app}\InkChange.bat"
Type: files; Name: "{app}\translate.bat"
Type: dirifempty; Name: "{app}"
Type: filesandordirs; Name: "{localappdata}\{#Name}\cache"
Type: filesandordirs; Name: "{localappdata}\{#Name}\result"

[Code]
var
  Fetched: String;

function Wanted(Name, Whole: String): Boolean;
var
  Size: Int64;
begin
  Result := not (FileSize64(ExpandConstant('{app}\models\translator\') + Name, Size) and (IntToStr(Size) = Whole));
end;

{ The app starts with the translator that was chosen here (app\mtengine\builtin.py, from_setup). Only when it is fetched now: whoever
  installs a newer version over it and has switched in the app meanwhile keeps that }
procedure CurStepChanged(Step: TSetupStep);
begin
  if Step = ssInstall then begin
    if WizardIsTaskSelected('model\gemma') and Wanted('{#ModelFile}', '{#ModelSize}') then Fetched := 'gemma';
    if WizardIsTaskSelected('model\qwen') and Wanted('{#QwenFile}', '{#QwenSize}') then Fetched := 'qwen';
  end;
  if (Step = ssPostInstall) and (Fetched <> '') then
    SaveStringToFile(ExpandConstant('{app}\models\translator\choice.txt'), Fetched + ' ' + GetDateTimeString('yyyy-mm-dd hh:nn:ss', '-', ':'), False);
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  Mine: String;
begin
  Mine := ExpandConstant('{localappdata}\{#Name}');
  if (Step = usPostUninstall) and DirExists(Mine) then
    if SuppressibleMsgBox('Delete your settings and word lists as well?' + #13#10#13#10 +
        'Your translated pages are not touched either way.', mbConfirmation, MB_YESNO or MB_DEFBUTTON2, IDNO) = IDYES then
      DelTree(Mine, True, True, True);
end;
