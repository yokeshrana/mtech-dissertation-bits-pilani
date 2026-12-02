#!/usr/bin/env bash
# 01_data_preparation · download Banking77 + CLINC150, map intents to agents, write splits and conversations.
source "$(dirname "$0")/../tools/common.sh"
step "Banking77 + CLINC150 from Hugging Face"
py prepare_data.py --config "$CONFIG"
