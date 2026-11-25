"""Optional: synthetic educational choice environment; no patients or clinical actions."""
import numpy as np

def train_q_learning(episodes=1500,seed=42):
    rng=np.random.default_rng(seed); q=np.zeros((3,3)); rewards=[]
    # States: 0/1/2 = synthetic learner progress; actions: 3 fictional lesson levels.
    for _ in range(episodes):
        state=0; total=0
        for step in range(8):
            a=int(rng.integers(3)) if rng.random()<.15 else int(q[state].argmax())
            success=rng.random() < (.85 if a==state else .20)
            next_state=min(2,state+1) if success else state
            reward=1.0 if success else -.2; done=success and state==2
            q[state,a]+=.1*(reward+(0 if done else .9*q[next_state].max())-q[state,a]); total+=reward
            state=next_state
            if done: break
        rewards.append(total)
    return {'q_table':q.tolist(),'policy':q.argmax(axis=1).tolist(),'mean_last_100_reward':float(np.mean(rewards[-100:])), 'scope':'synthetic learning only'}
