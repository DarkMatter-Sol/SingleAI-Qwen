# Build the probe and the window. Vulkan is compiled in. CPU is still the start mode.
$ErrorActionPreference = "Stop"
$root = Resolve-Path (Join-Path $PSScriptRoot "..")
$llama = Join-Path $root "third_party\llama.cpp\CMakeLists.txt"
$build = Join-Path $root "build"

if (-not (Test-Path $llama)) {
    Write-Host "llama.cpp is missing. Run scripts\fetch-llama.ps1 first."
    exit 1
}

if (-not $env:VULKAN_SDK) {
    Write-Host "The Vulkan SDK is required to compile the GPU button."
    Write-Host "Install it, open a new Developer PowerShell, then run this again."
    exit 1
}

cmake -S $root -B $build -G "Visual Studio 18 2026" -A x64 `
    -DGGML_NATIVE=OFF `
    -DGGML_CPU_ALL_VARIANTS=OFF `
    -DGGML_OPENMP=OFF `
    -DGGML_LLAMAFILE=ON `
    -DGGML_CUDA=OFF `
    -DGGML_VULKAN=ON `
    -DGGML_BLAS=OFF `
    -DBUILD_SHARED_LIBS=OFF `
    -DLLAMA_CURL=OFF `
    -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

cmake --build $build --config Release --target singleai-qwen-probe
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $build --config Release --target singleai-qwen-cli
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
cmake --build $build --config Release --target singleai-qwen-win
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "built $build\Release\singleai-qwen-probe.exe"
Write-Host "built $build\Release\singleai-qwen-cli.exe"
Write-Host "built $build\Release\singleai-qwen-win.exe"
