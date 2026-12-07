"""
This code uses a GA to train agents in GridWorld. Then it makes the final gen agent do 2 more runs in GridWorld: One where it can learn in the run
and one where it can't learn.
"""
from gridworld import GridWorld
import numpy as np
import pandas as pd
import pygad
import matplotlib.pyplot as plt

# number of times an agent is put into GridWorld during training.
EPOCHS = 1000

"""
Create a function approximation agent, test the agent in GridWorld, record the reward it gained.

:param solution: an array given by GA representing the agent's chromosome
    Chromosome is the weights + bias of a linear model (policy) and learning parameters (hardware)
    [[weights + bias for up], [weights + bias for down], [weights + bias for left], [weights + bias for right], gamma, alpha, epsilon ] 
    solution length = (4*13) + 3 = 55
:param: learning: If set to true, agent will be trained in GridWorld and obtain a learned policy. Otherwise, it will use the inital policy for all runs.
:param render: If set to true, renders visuals of the agent in GridWorld. Does not render if set to false. The plot shown is how a specific agent does in a specifc world.

:return sum reward: the reward the agent is able to achieve through its lifetime.
:return solution: the agent solution
"""
def function_approximation(solution, learning, render):
    learning_params = solution[-3:]
    # weights and bias for the 4 directions
    linear_model = solution[0:52].reshape(4,13)

    # instantiate the gridworld object
    world = GridWorld(size=5, 
                  state_includes_location=False, 
                  state_includes_sensory=True,  # this agent has features describing the state
                  randomize_each_trial=False,
                  wall_probability=0.1,
                  hazard_probability=0.1
                  )
    features = world.reset()

    # create a matrix of weights for each feature and action
    weights = pd.DataFrame(index=['up', 'down', 'left', 'right'], 
                        columns=list(features.keys()) + ['bias'], 
                        data=np.array(linear_model)
                        )

    # learning parameters 
    gamma = learning_params[0]
    alpha = learning_params[1]
    epsilon = learning_params[2] # Chance to choose a random action instead.
    epochs = EPOCHS

    all_reward = []
    # Where data is saved for plot.
    epoch_count = []

    for epoch in range(epochs):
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
        all_reward.append(reward)

        # For plotting
        if (render and epoch > (EPOCHS * 0.90)):
            epoch_count.append(epoch) # Save computer memory if not rendering

        # update weights (policy)
        if (learning):
            new_feature_vector = np.array(list(new_features.values()) + [1])
        
            best_Q_new_features = weights.dot(new_feature_vector).max()
            Q_for_executed_action = action_utilities[action]
            # Reward prediction error = experienced value - estimated value
            rpe = (reward + gamma * best_Q_new_features) - Q_for_executed_action
            # Tune weights to minimize square-RPE
            weights.loc[action] += alpha * rpe * feature_vector

        # View the agent late into its life
        if (render and epoch > (EPOCHS * 0.90)):
            world.render()

    # Visualize agent getting better at navigating
    if (render):
        plt.figure(figsize=(10, 6))
        plt.plot(epoch_count, np.cumsum(all_reward))
        plt.xlabel("# of epochs")
        plt.ylabel("reward")
        plt.show()

    # Get updated solution
    new_solution = weights.to_numpy().flatten()
    new_solution = np.append(new_solution, learning_params) # Append the learning parameters used

    # return reward obtained during agent's lifetme and the updated solution.
    return np.sum(all_reward), new_solution

       
        
"""
Fitness function for genetic algorhithm

:param ga_instance: a reference to the GA object - this param is just to comply with PyGad's required function signature; you wont need it
:param solution: the candidate solution to measure fitness for: linear models and learning parameters
:param solution_idx: the index of this solution within the bigger population. You won't need to use this either.
:return: the solution's fitness score
"""
def fitness_func(ga_instance, solution, solution_idx):
    # reward is fitness
    reward, _ = function_approximation(solution, learning=True, render=False)
    # Note: GA maximizes fitness
    return reward

"""
For each generation, print the current best solution weights for the actions
"""
def gen_print_weights(ga_instance):
    solution, solution_fitness, solution_idx = ga_instance.best_solution()
    weights = solution[0:52].reshape(4,13)

    print(f'Generation: {ga_instance.generations_completed}\nFitness: {solution_fitness}')
    print(f'Weights:')
    print(f'goal_up (up): {weights[0][2]}, hazard_up (up): {weights[0][1]}, goal_down (down): {weights[1][8]}, hazard_down (down): {weights[1][7]}, goal_left (left): {weights[2][11]}, hazard_left (left): {weights[2][10]}, goal_right (right): {weights[3][5]}, hazard_right (right): {weights[3][4]}')
    print(f'\n')

"""
Print the weights of a solution/agent.
"""
def print_weights(solution):
    weights = solution[0:52].reshape(4,13)
    print(f'goal_up (up): {weights[0][2]}, hazard_up (up): {weights[0][1]}, goal_down (down): {weights[1][8]}, hazard_down (down): {weights[1][7]}, goal_left (left): {weights[2][11]}, hazard_left (left): {weights[2][10]}, goal_right (right): {weights[3][5]}, hazard_right (right): {weights[3][4]}')
    print(f'\n')

# "MAIN FUNCTION"
rng = np.random.default_rng()

# instantiate the PyGad GA object
ga_instance = pygad.GA(num_generations=5,
                       num_parents_mating= 5,
                       fitness_func=fitness_func,
                       sol_per_pop=50,
                       num_genes= 55, # Length of solution array
                       parent_selection_type='tournament',
                       crossover_type='uniform',
                       mutation_type='random',
                       mutation_by_replacement=True,
                       random_mutation_min_val=-1,
                       random_mutation_max_val=1,
                       mutation_percent_genes=20,
                       on_generation=gen_print_weights,
                       gene_space = (
                            [{'low': -1, 'high': 1}] * 52 + # limit range of genes/mutations
                            [
                                {'low': 0.8, 'high': 0.99}, # gamma
                                {'low': 0.001, 'high': 0.2}, # alpha
                                {'low': 0.0, 'high': 1.0} # epsilon
                            ]
                        )
                       )

print("Running code...")
# Run the GA and get the final agent. Agents in GA have learning=True
ga_instance.run()
final_solution, final_solution_fitness, final_solution_idx = ga_instance.best_solution()

# NOTE: Maybe make # of epochs a passable parameter? Just have the solution do 1 epoch?

# Test the final agent with learning
training_solution_fitness, training_solution = function_approximation(final_solution, learning=True, render=True)
training_gamma, training_alpha, training_epsilon = training_solution[-3:]

print(f'Training solution: {training_solution}')
print(f'Training gamma:{training_gamma}')
print(f'Training alpha:{training_alpha}')
print(f'Training epsilon:{training_epsilon}')
print(f'Training fitness:{training_solution_fitness}')

# Test the final agent without learning
no_training_solution_fitness, no_training_solution = function_approximation(final_solution, learning=False, render=True)
no_training_gamma, no_training_alpha, no_training_epsilon = training_solution[-3:]

print(f'\nNo Training solution: {no_training_solution}')
print(f'No Training gamma:{no_training_gamma}')
print(f'No Training alpha:{no_training_alpha}')
print(f'No Training epsilon:{no_training_epsilon}')
print(f'No Training fitness:{no_training_solution_fitness}')

# See the weights of the 2 agents.
print("\nTRAINING")
print_weights(training_solution)

print("NO TRAINING")
print_weights(no_training_solution)
