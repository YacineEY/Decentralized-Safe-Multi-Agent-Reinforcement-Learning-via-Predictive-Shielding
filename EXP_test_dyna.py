import sys
import MAPF_exp as exp


print(dir(exp))
df=exp.run_density_k_agents_experiment(
    width=10, 
    height=10, 
    obstacle_densities=[0],
    k_values=[1,2],
    kdyna=None,
    max_agents=3,
    min_agents=2,
    num_runs_per_config=1,
    max_steps=100,
    L=500,
    training_episodes=2000,
    max_training_steps=200,
    min_distance_agents=2,
    min_distance_lava=1,
    seed=1,
    deadlock=True,
    max_vision_range='double'
)
df.to_csv('exp_test_dyna.csv', index=False)