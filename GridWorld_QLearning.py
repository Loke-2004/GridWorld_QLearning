import numpy as np
import matplotlib.pyplot as plt
import random

# Grid size
n = 4

# Rewards
goal = (3, 3)
penalties = [(0,3), (1,1), (2,2)]

def get_reward(state):
    if state == goal:
        return 10
    elif state in penalties:
        return -10
    else:
        return -1

# Actions: Up, Down, Left, Right
actions = [( -1,0 ), (1,0), (0,-1), (0,1)]

# Q-table
Q = np.zeros((n, n, 4))

alpha = 0.1   # Learning rate
gamma = 0.9   # Discount factor
epsilon = 0.2 # Exploration

episodes = 200
rewards_per_episode = []

# Move function
def move(state, action):
    x, y = state
    dx, dy = actions[action]
    nx, ny = x + dx, y + dy
    
    if nx < 0 or nx >= n or ny < 0 or ny >= n:
        return state  # hit wall
    return (nx, ny)

# Training
for ep in range(episodes):
    state = (0,0)
    total_reward = 0
    
    while state != goal:
        
        # Epsilon-greedy
        if random.uniform(0,1) < epsilon:
            action = random.randint(0,3)
        else:
            action = np.argmax(Q[state[0], state[1]])
        
        next_state = move(state, action)
        reward = get_reward(next_state)
        
        # Q-learning update
        Q[state[0], state[1], action] += alpha * (
            reward + gamma * np.max(Q[next_state[0], next_state[1]]) 
            - Q[state[0], state[1], action]
        )
        
        state = next_state
        total_reward += reward
    
    rewards_per_episode.append(total_reward)

# Plot Learning Curve
plt.figure()
plt.plot(rewards_per_episode)
plt.xlabel("Episodes")
plt.ylabel("Total Reward")
plt.title("Learning Curve")
plt.grid()
plt.show()

# Show Optimal Path
state = (0,0)
path = [state]

while state != goal:
    action = np.argmax(Q[state[0], state[1]])
    state = move(state, action)
    path.append(state)

print("Optimal Path:", path)
