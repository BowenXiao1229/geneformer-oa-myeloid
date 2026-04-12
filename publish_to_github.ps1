param(
    [string]$RemoteUrl = "https://github.com/NewYunming/geneformer-oa-myeloid.git",
    [string]$Branch = "main"
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $repoRoot

git branch -M $Branch

$remoteExists = $false
try {
    git remote get-url origin | Out-Null
    $remoteExists = $true
} catch {
    $remoteExists = $false
}

if (-not $remoteExists) {
    git remote add origin $RemoteUrl
} else {
    git remote set-url origin $RemoteUrl
}

git push -u origin $Branch
