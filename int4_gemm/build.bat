@echo off
setlocal
rem 用法: build.bat v0        -> 编译 v0.cu 为 v0.exe
rem      build.bat v0 512 512 512  -> 编译并直接运行

set NAME=%~1
if "%NAME%"=="" set NAME=v0

set NVCC=nvcc
where nvcc >nul 2>nul
if errorlevel 1 set NVCC=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.3\bin\nvcc.exe

echo [build] %NAME%.cu -^> %NAME%.exe  (arch=sm_120)
"%NVCC%" -O3 -std=c++17 -arch=sm_120 -lineinfo "%NAME%.cu" -o "%NAME%.exe"
if errorlevel 1 (
  echo [build] 编译失败
  exit /b 1
)
echo [build] 编译成功: %NAME%.exe

if not "%~2"=="" (
  echo [run] %NAME%.exe %2 %3 %4
  ".\%NAME%.exe" %2 %3 %4
)
endlocal