; Inno Setup script. Built by .github/workflows/build.yml:  ISCC /DAppVersion=0.1.7 /DSourceExe=... AETHERFRAME.iss
#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef SourceExe
  #define SourceExe "..\build\Release\AETHERFRAME.exe"
#endif

[Setup]
AppId={{8D3C5B1E-6F0A-4C2B-9E57-2A9F4B7C1D63}
AppName=AETHERFRAME
AppVersion={#AppVersion}
AppVerName=AETHERFRAME {#AppVersion}
AppPublisher=AETHERFRAME
DefaultDirName={autopf}\AETHERFRAME
DefaultGroupName=AETHERFRAME
DisableProgramGroupPage=yes
DisableWelcomePage=no
OutputBaseFilename=AETHERFRAME-Setup-{#AppVersion}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; no administrator prompt by default: installs for the current user only (the person can still choose "all users")
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
SetupIconFile=..\native\win\aetherframe.ico
UninstallDisplayName=AETHERFRAME
UninstallDisplayIcon={app}\AETHERFRAME.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Shortcuts:"

[Files]
Source: "{#SourceExe}"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\AETHERFRAME"; Filename: "{app}\AETHERFRAME.exe"
Name: "{autodesktop}\AETHERFRAME"; Filename: "{app}\AETHERFRAME.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\AETHERFRAME.exe"; Description: "Open AETHERFRAME now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{localappdata}\AETHERFRAME"
