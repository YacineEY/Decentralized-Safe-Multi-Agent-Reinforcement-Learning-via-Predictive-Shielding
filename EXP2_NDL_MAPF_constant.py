import sys
import MAPF_exp as exp


print(dir(exp))
df=exp.run_density_k_agents_experiment(
    width=10, 
    height=10, 
    obstacle_densities=[0],
    k_values=[1,2,3,4,5],
    kdyna=None,
    max_agents=8,
    min_agents=2,
    num_runs_per_config=5,
    max_steps=100,
    L=500,
    training_episodes=2000,
    max_training_steps=200,
    min_distance_agents=2,
    min_distance_lava=1,
    seed=2,
    deadlock=False,
    max_vision_range='constant'
)
df.to_csv('exp2_MAPF_NDL_constant.csv', index=False)