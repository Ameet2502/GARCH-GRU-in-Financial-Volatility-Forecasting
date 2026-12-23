# Windows Task Scheduler: run this daily on weekdays (for example 05:00 IST,
# after the US close). It refreshes data, forecasts and runs the monitor.
Set-Location -Path $PSScriptRoot\..
python -m volengine update-data
python -m volengine run-daily
python -m volengine verify | Out-File -FilePath logs\verify_latest.json -Encoding utf8
