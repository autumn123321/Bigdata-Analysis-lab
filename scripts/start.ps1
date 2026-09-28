$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
if (-not (Test-Path -LiteralPath '.env')) { Copy-Item -LiteralPath '.env.example' -Destination '.env' }
docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0) { throw 'Please start Docker Desktop and retry.' }
docker compose up -d --build
if ($LASTEXITCODE -ne 0) { throw 'Container startup failed. Run docker compose logs.' }
Write-Host 'Startup requested. The first startup may take a few minutes. Open http://localhost:8765 when healthy.'
docker compose ps
