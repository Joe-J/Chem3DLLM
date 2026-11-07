python reward_server.py &
llamafactory-cli train smiles_config_PPO.yaml > "${LOG_FILE:-ppo.log}" 2>&1
