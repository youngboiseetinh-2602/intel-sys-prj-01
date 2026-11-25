"""Optional simulation: educational lesson selection only."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[1]
class RLAgent:
    def __init__(self):
        self.policy=json.loads((ROOT/'artifacts/rl_q_table.json').read_text())['policy']
    def run(self, state: int):
        if state not in (0,1,2): raise ValueError('Invalid simulated state')
        return {'simulated_state':state,'lesson_action':self.policy[state],'scope':'synthetic education only'}
