import streamlit as st
import numpy as np
from game_env import WumpusEnv, Cell
from q_learning import QLearner
from utils import plot_grid
import time

st.set_page_config(page_title='Wumpus World RL', layout='centered')

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #071233 0%, #0b1b2b 100%);
    color: #e6eef8;
}
header .decoration {
    display: none;
}
.stButton>button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    padding: 8px 12px;
}
.stSlider>div>div>div>input {
    accent-color: #2563eb;
}
</style>
""", unsafe_allow_html=True)

st.title('🕸️ Wumpus World — A* + Q-Learning')

with st.sidebar:
    st.header('Controls')
    size = st.slider('Grid size', 4, 8, 6)
    n_pits = st.slider('Number of pits', 1, 6, 3)
    seed = st.number_input('Random seed (0 for random)', value=0)
    if seed == 0:
        seed = None
    hybrid = st.checkbox('Enable Hybrid (A* guidance)', value=True)
    episodes = st.number_input('Train episodes', min_value=10, max_value=2000, value=200)
    run_train = st.button('Train')
    reset_env = st.button('Reset Environment')

if 'env' not in st.session_state or reset_env:
    st.session_state.env = WumpusEnv(size=size, n_pits=n_pits, seed=seed)
    st.session_state.learner = QLearner(st.session_state.env)
    st.session_state.history = []

env = st.session_state.env
learner = st.session_state.learner

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader('Environment')
    grid = env.render_grid()
    fig = plot_grid(grid, title='Wumpus World', figsize=(5,5))
    st.pyplot(fig)
    st.markdown(f"**Agent:** {env.agent_pos}  \n**Gold:** {env.gold_pos}  \n**Wumpus:** {env.wumpus_pos}")

with col2:
    st.subheader('Training & Metrics')
    if run_train:
        progress = st.progress(0)
        metric_reward = st.empty()
        metric_eps = st.empty()
        chart = st.empty()
        chart_data = {'episode': [], 'total_reward': []}

        def on_ep(ep, total_reward, steps, eps_val):
            progress.progress(int(ep / max(1, episodes) * 100))
            metric_reward.metric('Last reward', total_reward)
            metric_eps.metric('Epsilon', round(eps_val, 3))
            chart_data['episode'].append(ep)
            chart_data['total_reward'].append(total_reward)
            if ep % 10 == 0:
                chart.line_chart({'Reward': chart_data['total_reward']})

        learner.alpha = 0.7
        learner.gamma = 0.9
        learner.epsilon = 1.0
        learner.epsilon_decay = 0.995
        hist = learner.train(episodes=int(episodes), hybrid=hybrid, on_episode_end=on_ep)
        st.session_state.history = hist
        st.success('Training finished')

    if st.session_state.history:
        last = st.session_state.history[-1]
        st.write(f"Last: Episode {last[0]}, Reward {last[1]}, Steps {last[2]}")
    if st.button('Show A* suggested path'):
        start = env.agent_pos
        goal = env.gold_pos
        path = None
        try:
            from astar import astar
            path = astar(start, goal, env.render_grid())
        except Exception as e:
            st.error('A* failed: ' + str(e))
        if path:
            st.write('Path:', path)
            g = env.render_grid()
            for p in path:
                if p != env.agent_pos and p != env.gold_pos:
                    g[p] = 9  # overlay value
            fig = plot_grid(g, title='A* suggested path', figsize=(5,5))
            st.pyplot(fig)

st.markdown('---')
st.subheader('Play / Step-through')
if st.button('Step Agent (greedy)'):
    s = env._get_state()
    a = learner.act_greedy(s)
    st.write('Action:', a)
    ns, r, d, _ = env.step(a)
    st.experimental_rerun()

if st.button('Reset & Randomize Layout'):
    env.change_layout()
    st.session_state.learner = QLearner(env)
    st.experimental_rerun()

st.markdown('---')
st.caption('Hybrid mode: with A* guidance the agent sometimes follows the A* suggestion to speed learning. Q-learning still updates its Q-table normally.')
