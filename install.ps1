param(
  [string]$Cuda = "",
  [switch]$Rollback,
  [switch]$NoModifyPath
)

& {
  param([string]$RequestedCuda, [switch]$RestorePrevious, [switch]$SkipPath)

  $ErrorActionPreference = "Stop"
  $ProgressPreference = "SilentlyContinue"
  [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

  $Arch = if ($env:PROCESSOR_ARCHITEW6432) { $env:PROCESSOR_ARCHITEW6432 } else { $env:PROCESSOR_ARCHITECTURE }
  if ($Arch -ne "AMD64") {
    throw "seppia requires Windows x86_64 (detected $Arch)."
  }

  $InstallDir = if ($env:SEPPIA_INSTALL_DIR) { $env:SEPPIA_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA "seppia" }
  $InstallDir = [IO.Path]::GetFullPath($InstallDir)
  $Store = Join-Path $InstallDir ".seppia-releases"
  $RollbackScript = Join-Path $Store "rollback.ps1"
  $Marker = Join-Path $Store "layout-v1"
  if ([IO.Directory]::Exists($Store)) {
    if (([IO.File]::GetAttributes($Store) -band [IO.FileAttributes]::ReparsePoint) -or
        -not [IO.File]::Exists($Marker) -or [IO.File]::ReadAllText($Marker) -ne "seppia releases v1") {
      throw "Refusing to use an unrecognized release store: $Store"
    }
  } elseif (-not $RestorePrevious) {
    $null = [IO.Directory]::CreateDirectory($Store)
    [IO.File]::WriteAllText($Marker, "seppia releases v1")
  }
  if ($RestorePrevious) {
    if (-not [IO.File]::Exists($RollbackScript)) { throw "No managed installation." }
    & $RollbackScript
    return
  }

  $ExplicitCuda = if ($RequestedCuda) { $RequestedCuda } elseif ($env:SEPPIA_CUDA) { $env:SEPPIA_CUDA } else { "" }
  if ($ExplicitCuda) {
    $CudaVariant = $ExplicitCuda.Trim().ToLowerInvariant()
    if ($CudaVariant -eq "cu134") {
      Write-Host "Using requested CUDA variant: cu134 (L2 hints ON; requires NVIDIA driver CUDA 13.4+, or 13.0+ on sm_86/sm_89/sm_120)"
    } elseif ($CudaVariant -eq "cu128") {
      Write-Host "Using requested CUDA variant: cu128 (CUDA 12.8+ driver)"
    } else {
      throw "Invalid CUDA variant '$ExplicitCuda' (expected 'cu134' or 'cu128')."
    }
  } else {
    $DriverCuda = ""
    $DriverMajor = 0
    $DriverMinor = 0
    $NativeCu134CubinsOnly = $false
    $SmiCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    $SmiExe = if ($SmiCmd) { $SmiCmd.Source } elseif ($env:ProgramFiles) { Join-Path $env:ProgramFiles "NVIDIA Corporation\NVSMI\nvidia-smi.exe" } else { "" }
    if ($SmiExe -and (Test-Path $SmiExe)) {
      $PrevEap = $ErrorActionPreference
      try {
        $ErrorActionPreference = "Continue"
        $SmiOut = (& $SmiExe 2>$null | Out-String)
        if ($SmiOut -match 'CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)') {
          $DriverMajor = [int]$Matches[1]
          $DriverMinor = [int]$Matches[2]
          $DriverCuda = "$($Matches[1]).$($Matches[2])"
        }
        $CapLines = @(& $SmiExe --query-gpu=compute_cap --format=csv,noheader 2>$null | ForEach-Object { "$_".Trim() } | Where-Object { $_ })
        if ($CapLines.Count -gt 0) {
          $NativeCaps = @("8.6", "8.9", "12.0")
          $NativeCu134CubinsOnly = ($CapLines | Where-Object { $NativeCaps -notcontains $_ }).Count -eq 0
        }
      } catch {
        $DriverCuda = ""
      } finally {
        $ErrorActionPreference = $PrevEap
      }
    }

    if ($DriverCuda) {
      if ($DriverMajor -gt 13 -or ($DriverMajor -eq 13 -and ($DriverMinor -ge 4 -or $NativeCu134CubinsOnly))) {
        $CudaVariant = "cu134"
        Write-Host "Detected NVIDIA driver CUDA $DriverCuda -> installing cu134 (L2 hints ON)"
      } else {
        $CudaVariant = "cu128"
        Write-Host "Detected NVIDIA driver CUDA $DriverCuda -> installing cu128 (PTX-safe fallback; cu134 requires driver 13.4+ on non-sm_86/89/120 GPUs)"
      }
    } else {
      $CudaVariant = "cu128"
      Write-Host "nvidia-smi unavailable -> defaulting to cu128 (override with SEPPIA_CUDA=cu134 or -Cuda cu134)"
    }
  }

  $Repo = "sfumato-ai/seppia"
  $Asset = "seppia-windows-x86_64-$CudaVariant.zip"
  $Version = if ($env:SEPPIA_VERSION) { $env:SEPPIA_VERSION } else { "latest" }
  if ($Version -eq "latest") {
    $Url = "https://github.com/$Repo/releases/latest/download/$Asset"
  } else {
    $Tag = if ($Version.StartsWith("v")) { $Version } else { "v$Version" }
    $Url = "https://github.com/$Repo/releases/download/$Tag/$Asset"
  }

  # The same switch routine is saved locally (including for irm | iex installs).
  # A fallback PATH entry keeps a complete, matching bundle available during directory moves.
  function Switch-SeppiaRelease {
    param([string]$Store, [string]$Candidate, [string]$NewHelper)
    $ErrorActionPreference = "Stop"
    $Current = Join-Path $Store "current"
    $Previous = Join-Path $Store "previous"
    $Retired = Join-Path $Store "upgrade-backup"
    $Swapping = Join-Path $Store "rollback-backup"

    $BadCurrent = Join-Path $Store "bad-current"
    $RollbackTarget = Join-Path $Store "rollback-pending"
    $ManifestName = ".bundle-sha256"

    function Get-BundleIdentity($Dir) {
      $Base = [IO.Path]::GetFullPath($Dir).TrimEnd('\', '/')
      $Parts = [Collections.Generic.List[string]]::new()
      foreach ($Member in @(Get-ChildItem -LiteralPath $Base -Recurse -Force | Sort-Object FullName)) {
        if ($Member.Attributes -band [IO.FileAttributes]::ReparsePoint) {
          throw "Unexpected release link: $($Member.FullName)"
        }
        $Relative = $Member.FullName.Substring($Base.Length + 1).Replace('\', '/')
        if (-not $Member.PSIsContainer -and $Relative -ne $ManifestName) {
          $Parts.Add($Relative + ':' + (Get-FileHash -LiteralPath $Member.FullName -Algorithm SHA256).Hash)
        }
      }
      $Sha = [Security.Cryptography.SHA256]::Create()
      try {
        $Bytes = [Text.Encoding]::UTF8.GetBytes(($Parts -join [string][char]10))
        return ([BitConverter]::ToString($Sha.ComputeHash($Bytes))).Replace('-', '')
      } finally { $Sha.Dispose() }
    }
    function Check-Bundle($Dir) {
      $Exe = Join-Path $Dir "bin/seppia.exe"
      if (-not [IO.File]::Exists($Exe)) { throw "Missing $Exe" }
      $Identity = Get-BundleIdentity $Dir
      $Manifest = Join-Path $Dir $ManifestName
      if ([IO.File]::Exists($Manifest) -and [IO.File]::ReadAllText($Manifest).Trim() -ne $Identity) {
        throw "Release contents changed: $Dir"
      }
      & $Exe --help *> $null
      if ($LASTEXITCODE -ne 0) { throw "$Exe failed its startup check ($LASTEXITCODE)." }
      return $Identity
    }
    function Get-HealthyIdentity($Dir) {
      if ([IO.Directory]::Exists($Dir)) {
        try { return (Check-Bundle $Dir) }
        catch { Write-Warning "Ignoring unhealthy rollback candidate: $_" }
      }
      return $null
    }
    function Seal-Bundle($Dir) {
      $Identity = Check-Bundle $Dir
      [IO.File]::WriteAllText((Join-Path $Dir $ManifestName), $Identity)
      return $Identity
    }

    function Complete-Rollback {
      # Retain the intended target even after the last directory move.
      $Pending = [IO.File]::Exists($RollbackTarget)
      $Target = if ($Pending) { [IO.File]::ReadAllText($RollbackTarget) } else { $null }
      if ($Pending -and $Target -notmatch '^[A-Fa-f0-9]{64}$') { throw "Invalid rollback journal." }
      if (-not [IO.Directory]::Exists($Swapping)) {
        if (-not $Pending) { return $false }
        if ([IO.Directory]::Exists($Current) -and (Get-HealthyIdentity $Current) -eq $Target) {
          [IO.File]::Delete($RollbackTarget)
          return $true
        }
        if (-not [IO.Directory]::Exists($Current) -or -not [IO.Directory]::Exists($Previous) -or
            (Check-Bundle $Previous) -ne $Target) { throw "Conflicting rollback state; releases left untouched." }
        [IO.Directory]::Move($Current, $Swapping)
      }
      if (-not [IO.Directory]::Exists($Current)) {
        if (-not [IO.Directory]::Exists($Previous)) { throw "Missing rollback target." }
        try {
          $Identity = Check-Bundle $Previous
          if ($Pending -and $Identity -ne $Target) { throw "Rollback target changed." }
          [IO.Directory]::Move($Previous, $Current)
        } catch {
          # Restore the original entry point if the target move fails.
          if (-not [IO.Directory]::Exists($Current)) { [IO.Directory]::Move($Swapping, $Current) }
          throw
        }
      }
      if ([IO.Directory]::Exists($Previous)) { throw "Conflicting rollback state; releases left untouched." }
      if ($Pending -and (Check-Bundle $Current) -ne $Target) { throw "Rollback target changed." }
      if (Get-HealthyIdentity $Swapping) { [IO.Directory]::Move($Swapping, $Previous) }
      else { [IO.Directory]::Delete($Swapping, $true) }
      if ($Pending) { [IO.File]::Delete($RollbackTarget) }
      return $true
    }

    function Recover-Switch {
      foreach ($Slot in @($Current, $Previous, $Swapping, $Retired, $BadCurrent)) {
        if ([IO.Directory]::Exists($Slot) -and ([IO.File]::GetAttributes($Slot) -band [IO.FileAttributes]::ReparsePoint)) {
          throw "Refusing to follow an unexpected release directory link: $Slot"
        }
      }
      $RecoveredRollback = Complete-Rollback
      $RepairCommitted = [IO.Directory]::Exists($Current) -and [IO.Directory]::Exists($BadCurrent)
      if (-not [IO.Directory]::Exists($Current) -and [IO.Directory]::Exists($Previous)) {
        $OnlyPrevious = -not [IO.Directory]::Exists($Retired)
        if ($OnlyPrevious -and -not $Candidate) { $null = Check-Bundle $Previous }
        [IO.Directory]::Move($Previous, $Current)
        # Restoring the only saved version completes an explicit rollback.
        # In an interrupted upgrade with a retired generation, continue the
        # explicit command against the restored previous release instead.
        if ($OnlyPrevious) { $RecoveredRollback = $true }
      }
      if ([IO.Directory]::Exists($Retired)) {
        if (-not $RepairCommitted -and -not [IO.Directory]::Exists($Previous)) { [IO.Directory]::Move($Retired, $Previous) }
        else { [IO.Directory]::Delete($Retired, $true) }
      }
      if ([IO.Directory]::Exists($BadCurrent)) {
        # A failed repair may have left only the damaged old release.
        if (-not [IO.Directory]::Exists($Current)) { [IO.Directory]::Move($BadCurrent, $Current) }
        else { [IO.Directory]::Delete($BadCurrent, $true) }
      }
      return $RecoveredRollback
    }

    $Lock = [IO.File]::Open((Join-Path $Store "lock"), "OpenOrCreate", "ReadWrite", "None")
    try {
      $RecoveredRollback = Recover-Switch
      if (-not $Candidate) {
        if (-not $RecoveredRollback) {
          if (-not [IO.Directory]::Exists($Previous)) { throw "No previous working release." }
          $Target = Check-Bundle $Previous
          $PendingFile = Join-Path $Store ("rollback-pending-" + [Guid]::NewGuid())
          try {
            [IO.File]::WriteAllText($PendingFile, $Target)
            [IO.File]::Move($PendingFile, $RollbackTarget)
          } finally { if ([IO.File]::Exists($PendingFile)) { [IO.File]::Delete($PendingFile) } }
          $null = Complete-Rollback
        }
        Write-Host "Rolled back to previous release."
        return
      }
      $Identity = Seal-Bundle $Candidate
      $Helper = Join-Path $Store "rollback.ps1"
      if ([IO.File]::Exists($Helper)) {
        [IO.File]::Replace($NewHelper, $Helper, (Join-Path (Split-Path -Parent $NewHelper) "old-helper.ps1"))
      } else { [IO.File]::Move($NewHelper, $Helper) }
      if (-not [IO.Directory]::Exists($Current)) {
        # Never replace a shared legacy bin/ or copy arbitrary user content into a slot.
        $Legacy = Join-Path (Split-Path -Parent $Store) "bin"
        $OldExe = Join-Path $Legacy "seppia.exe"
        if ([IO.File]::Exists($OldExe)) {
          $Adopt = Join-Path (Split-Path -Parent $Candidate) "legacy"
          $AdoptBin = [IO.Directory]::CreateDirectory((Join-Path $Adopt "bin")).FullName
          [IO.File]::Copy($OldExe, (Join-Path $AdoptBin "seppia.exe"))
          # v0.8.5 shipped CUDA runtime + cuBLASLt DLLs; v0.8.6 also
          # shipped three adjacent MSVC CRT DLLs. Later packages may be static.
          foreach ($Dll in [IO.Directory]::GetFiles($Legacy, "*.dll")) {
            $Name = [IO.Path]::GetFileName($Dll)
            if ($Name -match '^(cublasLt64_\d+|cudart64_\d+|vcruntime140|vcruntime140_1|msvcp140)\.dll$') {
              [IO.File]::Copy($Dll, (Join-Path $AdoptBin $Name))
            }
          }
          $null = Seal-Bundle $Adopt
          [IO.Directory]::Move($Adopt, $Current)
        }
      }
      $ActiveId = Get-HealthyIdentity $Current
      if ($ActiveId -and $ActiveId -eq $Identity) {
        Write-Host "Requested release already installed."
        return
      }
      if ($ActiveId) {
        if ([IO.Directory]::Exists($Previous)) { [IO.Directory]::Move($Previous, $Retired) }
      } else {
        $PreviousId = Get-HealthyIdentity $Previous
        if ([IO.Directory]::Exists($Previous) -and (-not $PreviousId -or $PreviousId -eq $Identity)) {
          [IO.Directory]::Move($Previous, $Retired)
        }
      }
      try {
        if ([IO.Directory]::Exists($Current)) {
          if ($ActiveId) { [IO.Directory]::Move($Current, $Previous) }
          else { [IO.Directory]::Move($Current, $BadCurrent) }
        }
        [IO.Directory]::Move($Candidate, $Current)
      } catch { $null = Recover-Switch; throw }
      foreach ($Obsolete in @($Retired, $BadCurrent)) {
        if ([IO.Directory]::Exists($Obsolete)) {
          try { [IO.Directory]::Delete($Obsolete, $true) }
          catch { Write-Warning "Installed; old backup cleanup deferred until next run."; break }
        }
      }
    } finally { $Lock.Dispose() }
  }

  $Tmp = [IO.Directory]::CreateDirectory((Join-Path $Store (".stage-" + [Guid]::NewGuid()))).FullName
  $Candidate = Join-Path $Tmp "release"
  $Archive = Join-Path $Tmp $Asset
  try {
    Write-Host "Downloading $Asset ($Version)..."
    Invoke-WebRequest -Uri $Url -OutFile $Archive -UseBasicParsing
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $null = [IO.Directory]::CreateDirectory((Join-Path $Candidate "bin"))
    $Zip = [IO.Compression.ZipFile]::OpenRead($Archive)
    try {
      foreach ($Entry in $Zip.Entries) {
        $Name = $Entry.FullName.Replace('\', '/')
        if ($Name -eq "bin/") { continue }
        if ($Name -notmatch '^(bin/(seppia\.exe|[A-Za-z0-9_-]+\.dll)|LICENSE|THIRD_PARTY_NOTICES\.txt)$') {
          throw "Unexpected release member: $Name"
        }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($Entry, (Join-Path $Candidate $Name), $false)
      }
    } finally { $Zip.Dispose() }
    $Major = if ($CudaVariant -eq "cu134") { 13 } else { 12 }
    foreach ($Required in @("bin/seppia.exe", "bin/cublasLt64_$Major.dll", "LICENSE", "THIRD_PARTY_NOTICES.txt")) {
      if (-not [IO.File]::Exists((Join-Path $Candidate $Required))) { throw "Incomplete release: missing $Required" }
    }

    $Body = '& {' + [Environment]::NewLine + (Get-Command Switch-SeppiaRelease).Definition +
            [Environment]::NewLine + '} -Store $PSScriptRoot'
    $NewHelper = Join-Path $Tmp "rollback.ps1"
    [IO.File]::WriteAllText($NewHelper, $Body)
    Switch-SeppiaRelease -Store $Store -Candidate $Candidate -NewHelper $NewHelper
  } finally { if ([IO.Directory]::Exists($Tmp)) { [IO.Directory]::Delete($Tmp, $true) } }

  $Primary = Join-Path $Store "current/bin"
  $Fallback = Join-Path $Store "previous/bin"
  function Add-ReleasePaths([string]$OldPath) {
    (@($Primary, $Fallback) + @($OldPath -split ';' | Where-Object {
        $_ -and $_.TrimEnd('\', '/') -ine $Primary -and $_.TrimEnd('\', '/') -ine $Fallback
    })) -join ';'
  }
  $OldUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
  $NewUserPath = Add-ReleasePaths $OldUserPath
  if (-not $SkipPath -and $NewUserPath -ne $OldUserPath) {
    [Environment]::SetEnvironmentVariable("Path", $NewUserPath, "User")
    Write-Host "Updated User PATH (restart other terminals to pick it up)."
  }
  if (-not $SkipPath) { $env:Path = Add-ReleasePaths $env:Path }
  $SeppiaExe = Join-Path $Primary "seppia.exe"
  Write-Host "Installed seppia to $SeppiaExe"
  Write-Host "Offline rollback: & '$RollbackScript'"
  & $SeppiaExe doctor
} -RequestedCuda $Cuda -RestorePrevious:$Rollback -SkipPath:$NoModifyPath
