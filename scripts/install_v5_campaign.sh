#!/bin/bash
set -euo pipefail
unit="$HOME/.config/systemd/user/minillm-v5-100m.service"
mkdir -p "$(dirname "$unit")" artifacts/v5-auto-100m
if [[ -f "$unit" ]] && ! grep -Fqx "WorkingDirectory=$PWD" "$unit";then
    echo "Different workspace already owns $unit" >&2
    exit 1
fi
cat >"$unit" <<UNIT
[Unit]
Description=MiniLLM PR23 internal pretraining campaign
StartLimitIntervalSec=3600
StartLimitBurst=8
[Service]
WorkingDirectory=$PWD
ExecStart=/bin/bash "$PWD/scripts/v5_campaign.sh"
StandardOutput=append:$PWD/artifacts/v5-auto-100m/campaign.log
StandardError=inherit
Restart=on-failure
RestartSec=120
TimeoutStopSec=60
Nice=5
MemoryHigh=5G
MemoryMax=7G
MemorySwapMax=1G
[Install]
WantedBy=default.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now minillm-v5-100m.service
