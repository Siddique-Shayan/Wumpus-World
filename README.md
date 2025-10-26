# Wumpus World RL - A* + Q-learning Streamlit App

## Overview
This project implements a Wumpus World grid environment and demonstrates a hybrid approach:
- A* pathfinding (used as a guidance/suggestion)
- Q-learning (table-based) with ε-greedy exploration
- Streamlit UI for visualization and controls

## Folder structure
```
wumpus_world_rl/
├── game_env.py
├── astar.py
├── q_learning.py
├── utils.py
├── app.py
├── requirements.txt
└── README.md
```

## Setup (Linux / macOS)
```bash
git clone <this-repo>   # or download the zip
cd wumpus_world_rl
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Setup (Windows PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- The app uses a simple table-based Q-learning implementation. No GPU needed.
- To extend, consider adding:
  - Deep Q-Network (DQN) with PyTorch / TensorFlow
  - Multiple agents or competitive modes
  - Saving/loading Q-tables
