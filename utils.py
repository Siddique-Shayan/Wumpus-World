import matplotlib.pyplot as plt
import numpy as np
from game_env import Cell

def plot_grid(grid, title=None, figsize=(4,4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xticks(np.arange(-0.5, grid.shape[1], 1))
    ax.set_yticks(np.arange(-0.5, grid.shape[0], 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(True)

    for (i, j), val in np.ndenumerate(grid):
        if val == Cell.EMPTY:
            color = 'white'
        elif val == Cell.WALL:
            color = 'black'
        elif val == Cell.PIT:
            color = 'red'
        elif val == Cell.WUMPUS:
            color = 'purple'
        elif val == Cell.GOLD:
            color = 'gold'
        elif val == Cell.AGENT:
            color = 'deepskyblue'
        else:
            # custom path overlay value
            color = 'lightgreen'
        rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=color, edgecolor='gray')
        ax.add_patch(rect)
    if title:
        ax.set_title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    return fig
