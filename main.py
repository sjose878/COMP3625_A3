from gridworld import GridWorld
import numpy as np
import pandas as pd
import pygad
import matplotlib.pyplot as plt

"""
Create a function approximation agent, test the agent in GridWorld, record the reward it gained.

:param solution: an array given by GA to maximize fitness (reward)
What does solution array look like?
solution = [gamma, alpha, epsilon]? len = 3
OR
solution = [weight1 + weight2 + ... + bias]? len = 13
Both? [gamma, alpha, epsilon, w1, w2, ... + b] len = 16
"""
def functionApproximation(solution):
    # create a matrix of weights for each feature and action
    weights = pd.DataFrame(index=['up', 'down', 'left', 'right'], 
                        columns=list(features.keys()) + [ 'bias'], 
                        data=np.random.random(size=(4, len(features)+1))
                        )

    # learning parameters 
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1 # Chance to choose a random action instead.
    steps = 5000

    # Where data is saved for plot.
    #all_reward = []
    #num_steps = []

    for step in range(steps):
        feature_vector = []
        action_utilities = []
        features = world.get_current_state()

        feature_vector = np.array(list(features.values()) + [1]) # + 1 for the bias column
        # dot product the weights matrix with vector of features.
        action_utilities = weights.dot(feature_vector)

        # e-greedy algorhithm
        if (epsilon > rng.random()):
            action = rng.choice(weights.index)
        else:
            # choose action. The action with the highest utiltity calculated with a linear model.
            action = action_utilities.idxmax()

        # Take the action and get info on new state
        new_features, reward = world.step(action)

        # For plotting
        #all_reward.append(reward)
        #num_steps.append(step)
        
        new_feature_vector = np.array(list(new_features.values()) + [1])

        # update weights
        best_Q_new_features = weights.dot(new_feature_vector).max()
        Q_for_executed_action = action_utilities[action]
        rpe = (reward + gamma * best_Q_new_features) - Q_for_executed_action
        # Tune weights to minimize square-RPE
        weights.loc[action] += alpha * rpe * feature_vector

        #world.render()

        """
        plt.plot(num_steps, np.cumsum(all_reward))

        plt.xlabel("# of steps")
        plt.ylabel("reward")

        plt.show()
        """
        
"""
Fitness function for genetic algorhithm

:param ga_instance: a reference to the GA object - this param is just to comply with PyGad's required function signature; you wont need it
:param solution: the candidate solution to measure fitness for:
:param solution_idx: the index of this solution within the bigger population. You won't need to use this either.
:return: the solution's fitness score
"""
def fitness_func(ga_instance, solution, solution_idx):
    # reward = fitness
    reward = functionApproximation(solution)

    # Note: GA maximizes fitness
    return reward

# "MAIN" FUNCTION

rng = np.random.default_rng()

# instantiate the gridworld object
world = GridWorld(size=5, 
                  state_includes_location=False, 
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=False,
                  wall_probability=0.1
                  )
features = world.reset()

# instantiate the PyGad GA object
ga_instance = pygad.GA(num_generations=200,
                       num_parents_mating= 10,
                       fitness_func=fitness_func,
                       sol_per_pop=100,
                       num_genes=LENGTH OF SOLUTION ARRAY,
                       init_range_low=-4,
                       init_range_high=5,
                       parent_selection_type='rws',
                       crossover_type=IDK,
                       mutation_type='random',
                       mutation_by_replacement=True,
                       random_mutation_min_val=-1,
                       random_mutation_max_val=1,
                       mutation_percent_genes=20)


