<#
.SYNOPSIS
    Tạo môi trường Python chạy bằng CPU trên Windows cho dự án DL-COL.

.DESCRIPTION
    - Tạo virtualenv tại <thư mục dự án>\.venv bằng Python 3.11 (qua Python Launcher "py").
    - Cài thư viện trong requirements-cpu.txt (TensorFlow bản CPU + thư viện dùng chung).
    - Đăng ký Jupyter kernel "Python (DL-COL CPU)".
    - Chạy scripts\check_env.py để kiểm tra.
    Chạy lại nhiều lần đều an toàn: chỉ cài bổ sung / cập nhật cho khớp requirements.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_cpu.ps1

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_cpu.ps1 -Recreate
    (xoá .venv cũ và tạo lại từ đầu)
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.11",
    [string]$VenvDir = ".venv",
    [string]$KernelName = "dl-col-cpu",
    [string]$KernelDisplayName = "Python (DL-COL CPU)",
    [switch]$Recreate,
    [switch]$NoKernel,
    [switch]$SkipCheck
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

function Write-Step([string]$Message) {
    Write-Host ""
    Write-Host "==> $Message" -ForegroundColor Cyan
}

# Chạy một chương trình ngoài (python, pip...) và dừng script nếu nó trả về mã lỗi.
# Đặt ErrorActionPreference = Continue trong hàm để cảnh báo ghi ra stderr (vd. của pip)
# không bị PowerShell 5.1 coi là lỗi nghiêm trọng.
function Invoke-Native([string]$Exe, [string[]]$Arguments) {
    $ErrorActionPreference = "Continue"
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Lệnh thất bại (exit code $LASTEXITCODE): $Exe $($Arguments -join ' ')"
    }
}

function Get-PythonMinor([string]$Exe, [string[]]$PrefixArgs = @()) {
    $ErrorActionPreference = "Continue"
    $out = & $Exe @PrefixArgs -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
    return ($out | Select-Object -First 1).ToString().Trim()
}

function Get-BasePython([string]$Version) {
    $ErrorActionPreference = "Continue"
    if (-not (Get-Command py -ErrorAction SilentlyContinue)) { return $null }
    $exe = & py "-$Version" -c "import sys; print(sys.executable)" 2>$null
    if ($LASTEXITCODE -ne 0 -or -not $exe) { return $null }
    return ($exe | Select-Object -First 1).ToString().Trim()
}

# --- 1. Tìm Python gốc ---------------------------------------------------------
Write-Step "Tìm Python $PythonVersion"
$BasePython = Get-BasePython $PythonVersion
if (-not $BasePython) {
    throw ("Không tìm thấy Python $PythonVersion. Cài bằng lệnh: " +
           "winget install -e --id Python.Python.$PythonVersion  (rồi mở lại terminal)")
}
Write-Host "  Python gốc: $BasePython"

# --- 2. Tạo / dùng lại virtualenv ----------------------------------------------
$VenvPath = Join-Path $ProjectRoot $VenvDir
$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

if ($Recreate -and (Test-Path $VenvPath)) {
    Write-Step "Xoá môi trường cũ: $VenvPath"
    Remove-Item -Recurse -Force $VenvPath
}

if (Test-Path $VenvPython) {
    $have = Get-PythonMinor $VenvPython
    if ($have -ne $PythonVersion) {
        throw "Môi trường $VenvPath đang dùng Python $have (khác $PythonVersion). Chạy lại với -Recreate."
    }
    Write-Step "Dùng lại môi trường có sẵn: $VenvPath"
} else {
    Write-Step "Tạo virtualenv: $VenvPath"
    Invoke-Native $BasePython @("-m", "venv", $VenvPath)
}

# --- 3. Cài thư viện ------------------------------------------------------------
Write-Step "Nâng cấp pip / setuptools / wheel"
Invoke-Native $VenvPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")

Write-Step "Cài thư viện từ requirements-cpu.txt (lần đầu có thể mất vài phút)"
Invoke-Native $VenvPython @("-m", "pip", "install", "-r", (Join-Path $ProjectRoot "requirements-cpu.txt"))

# --- 4. Jupyter kernel ----------------------------------------------------------
if (-not $NoKernel) {
    Write-Step "Đăng ký Jupyter kernel: $KernelDisplayName"
    Invoke-Native $VenvPython @("-m", "ipykernel", "install", "--user",
                                "--name", $KernelName, "--display-name", $KernelDisplayName)
}

# --- 5. Kiểm tra ----------------------------------------------------------------
if (-not $SkipCheck) {
    Write-Step "Kiểm tra môi trường"
    Invoke-Native $VenvPython @((Join-Path $ProjectRoot "scripts\check_env.py"))
}

Write-Host ""
Write-Host "HOÀN TẤT. Kích hoạt môi trường CPU bằng:" -ForegroundColor Green
Write-Host "    .\$VenvDir\Scripts\Activate.ps1"
Write-Host "Jupyter/VS Code: chọn kernel '$KernelDisplayName' hoặc interpreter $VenvPython"
