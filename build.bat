:: Copyright (c) 2026 Softik Inquisitor (@softik_inquisitor) - All Rights Reserved. Proprietary (see LICENSE).
@echo off
setlocal

if defined VSCMD_VER goto :have_vs

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
	for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
)
if defined VSDIR if exist "%VSDIR%\VC\Auxiliary\Build\vcvars32.bat" goto :init_vs

for %%d in (
	"C:\Program Files\Microsoft Visual Studio\2022\Enterprise"
	"C:\Program Files\Microsoft Visual Studio\2022\Professional"
	"C:\Program Files\Microsoft Visual Studio\2022\Community"
	"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
) do (
	if exist "%%~d\VC\Auxiliary\Build\vcvars32.bat" (
		set "VSDIR=%%~d"
		goto :init_vs
	)
)

echo ERROR: Visual Studio 2022 C++ x86 tools not found.
exit /b 1

:init_vs
call "%VSDIR%\VC\Auxiliary\Build\vcvars32.bat" >nul || exit /b 1

:have_vs
cd /d "%~dp0"
set "OBJ_DIR=build\obj"
set "OUT_ASI=build\ModernCore.asi"
if not exist "%OBJ_DIR%" mkdir "%OBJ_DIR%"

set "MC_PRECOMP_FLAGS="
if exist tools\gen_shaders.cpp (
	cl /nologo /O2 /MT /EHsc /std:c++20 /utf-8 tools\gen_shaders.cpp /Fo:build\ /Fe:build\gen_shaders.exe d3dcompiler.lib >nul || exit /b 1
	build\gen_shaders.exe build\precompiled_shaders.h || exit /b 1
	set "MC_PRECOMP_FLAGS=/DMC_HAS_PRECOMPILED_SHADERS /Ibuild"
)

cl /nologo /MP /c /O2 /GL /Gw /arch:SSE2 /MT /GR- /EHs-c- /W4 /WX /std:c++20 /utf-8 /DNDEBUG /DNOMINMAX %MC_EXTRA_CFLAGS% %MC_PRECOMP_FLAGS% /Isrc /Fo"%OBJ_DIR%\\" ^
	src\main.cpp src\core\*.cpp src\input\*.cpp src\sim\*.cpp src\gfx\*.cpp src\retained\*.cpp src\ui\*.cpp || exit /b 1

link /nologo /DLL /LTCG /OPT:REF /OPT:ICF /INCREMENTAL:NO /OUT:"%OUT_ASI%" ^
	"%OBJ_DIR%\*.obj" ^
	/DELAYLOAD:dxgi.dll /DELAYLOAD:d3d11.dll /DELAYLOAD:D3DCOMPILER_47.dll /DELAYLOAD:WINHTTP.dll ^
	delayimp.lib user32.lib gdi32.lib kernel32.lib advapi32.lib shell32.lib psapi.lib winmm.lib dxgi.lib d3d11.lib dxguid.lib d3dcompiler.lib winhttp.lib || exit /b 1

copy /y "%OUT_ASI%" "build\ModernCore(tg @softik_inquisitor).asi" >nul || exit /b 1
echo OK: "%OUT_ASI%"
