import numpy as np
import random
from astar import astar

class QLearner:
    def __init__(self, env, alpha=0.7, gamma=0.9, epsilon=1.0, epsilon_decay=0.995, min_epsilon=0.01, hybrid_prob=0.2):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.hybrid_prob = hybrid_prob
        self.n_states = env.size * env.size
        self.n_actions = env.action_space
        self.Q = np.zeros((self.n_states, self.n_actions))

    def choose_action(self, state, use_astar=False):
        if use_astar and random.random() < self.hybrid_prob:
            grid = self.env.render_grid()
            start = self.env.get_pos_from_state(state)
            goal = self.env.gold_pos
            path = astar(start, goal, grid)
            if path and len(path) >= 2:
                next_cell = path[1]
                dr = next_cell[0] - start[0]
                dc = next_cell[1] - start[1]
                if dr == -1 and dc == 0:
                    return 0
                if dr == 1 and dc == 0:
                    return 1
                if dr == 0 and dc == -1:
                    return 2
                if dr == 0 and dc == 1:
                    return 3
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        else:
            return int(np.argmax(self.Q[state]))

    def train(self, episodes=500, max_steps=200, hybrid=True, on_episode_end=None):
        history = []
        for ep in range(1, episodes + 1):
            state = self.env.reset()
            total_reward = 0
            done = False
            steps = 0
            while not done and steps < max_steps:
                action = self.choose_action(state, use_astar=hybrid)
                next_state, reward, done, _ = self.env.step(action)
                old = self.Q[state, action]
                self.Q[state, action] = old + self.alpha * (reward + self.gamma * np.max(self.Q[next_state]) - old)
                state = next_state
                total_reward += reward
                steps += 1
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)
            history.append((ep, total_reward, steps, self.epsilon))
            if on_episode_end:
                on_episode_end(ep, total_reward, steps, float(self.epsilon))
        return history

    def act_greedy(self, state):
        return int(np.argmax(self.Q[state]))
