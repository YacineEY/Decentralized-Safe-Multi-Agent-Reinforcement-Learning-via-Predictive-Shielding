import sys
import MAPF_exp as exp


print(dir(exp))
df=exp.run_density_k_agents_experiment(
    width=10, 
    height=10, 
    obstacle_densities=[0,0.05,0.1,0.2,0.3,0.4,0.5],
    k_values=[7],
    kdyna=[1,2,3,4,5,6],
    max_agents=4,
    min_agents=4,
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
print(df)
df.to_csv('exp1_stat.csv', index=False)