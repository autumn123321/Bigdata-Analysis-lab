$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
docker compose stop
Write-Host 'Stopped. HDFS and runtime results are retained.'
