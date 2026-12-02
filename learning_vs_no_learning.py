"""
This code creates two GAs. One where agents can learn and another where agents cannot learn. 
"""
from gridworld import GridWorld
import numpy as np
import pandas as pd
import pygad
import matplotlib.pyplot as plt

# number of times an agent is put into GridWorld during training.
EPOCHS = 1000

# GA variables
NUM_GENERATIONS = 5 
NUM_PARENTS_MATING = 5
#fitness_func=fitness_func,
SOL_PER_POP= 10
NUM_GENES= 55 # Length of solution array
PARENT_SELECTION_TYPE = 'rws'
CROSSOVER_TYPE = 'uniform'
MUTATION_TYPE = 'random'
MUTATION_BY_REPLACEMENT = True
RANDOM_MUTATION_MIN_VAL = -1
RANDOM_MUTATION_MAX_VAL = 1
MUTATATION_PERCENT_GENES= 20
#on_generation=gen_print_weights,
GENE_SPACE = (
    [{'low': -1, 'high': 1}] * 52 + # limit range of genes/mutations
    [
        {'low': 0.8, 'high': 0.99}, # gamma
        {'low': 0.001, 'high': 0.2}, # alpha
        {'low': 0.0, 'high': 1.0} # epsilon
    ]
)

"""
Create a function approximation agent, test the agent in GridWorld, record the reward it gained.

:param solution: an array given by GA representing the agent's chromosome
    Chromosome is the weights + bias of a linear model (policy) and learning parameters (hardware)
    [[weights + bias for up], [weights + bias for down], [weights + bias for left], [weights + bias for right], gamma, alpha, epsilon ] 
    solution length = (4*13) + 3 = 55
:param: learning: If set to true, agent will be trained in GridWorld and obtain a learned policy. Otherwise, it will use the inital policy for all runs.
:param render: If set to true, renders visuals of the agent in GridWorld. Does not render if set to false. The plot shown is how a specific agent does in a specifc world.

:return sum reward: the reward the agent is able to achieve through its lifetime.
"""
def function_approximation(solution, learning, render):
    learning_params = solution[-3:]
    # weights and bias for the 4 directions
    linear_model = solution[0:52].reshape(4,13)

    # instantiate the gridworld object
    world = GridWorld(size=6, 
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
        if (render):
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
    # return reward obtained during agent's lifetme.
    return np.sum(all_reward)

       
        
"""
Fitness function for genetic algorhithm with learning agents,

:param ga_instance: a reference to the GA object - this param is just to comply with PyGad's required function signature; you wont need it
:param solution: the candidate solution to measure fitness for: linear models and learning parameters
:param solution_idx: the index of this solution within the bigger population. You won't need to use this either.
:return: the solution's fitness score
"""
def fitness_func_learning(ga_instance, solution, solution_idx):
    # reward is fitness
    reward = function_approximation(solution, learning=True, render=False)
    # Note: GA maximizes fitness
    return reward

"""
Fitness function for genetic algorhithm with non-learning agents,

:param ga_instance: a reference to the GA object - this param is just to comply with PyGad's required function signature; you wont need it
:param solution: the candidate solution to measure fitness for: linear models and learning parameters
:param solution_idx: the index of this solution within the bigger population. You won't need to use this either.
:return: the solution's fitness score
"""
def fitness_func_no_learning(ga_instance, solution, solution_idx):
    # reward is fitness
    reward = function_approximation(solution, learning=False, render=False)
    # Note: GA maximizes fitness
    return reward

"""
Wrapper function for GA on_generation
"""
def on_gen(ga_intance):
    return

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
Save the best fitness per generation. This is for plotting fitness vs generation of GA + learning
"""
def record_gen_fitness_learning(ga_instance):
    print(f'GA + Learning generation: {ga_instance.generations_completed}')
    solution, solution_fitness, solution_idx = ga_instance.best_solution()
    learning_gen_count.append(ga_instance.generations_completed)
    learning_fitness.append(solution_fitness)
    # also get mean fitness?

"""
Save the best fitness per generation. This is for plotting fitness vs generation of GA with no learning
"""
def record_gen_fitness_no_learning(ga_instance):
    print(f'Only GA generation: {ga_instance.generations_completed}')
    solution, solution_fitness, solution_idx = ga_instance.best_solution()
    no_learning_gen_count.append(ga_instance.generations_completed)
    no_learning_fitness.append(solution_fitness)
    # also get mean fitness?

# "MAIN FUNCTION"
rng = np.random.default_rng()

# For plotting learning GA's fitness vs gen count
learning_gen_count = []
learning_fitness = []
no_learning_gen_count = []
no_learning_fitness = []

# instantiate the PyGad GA objects
# the agents in this GA can learn to improve their policy.
ga_learning = pygad.GA(num_generations=NUM_GENERATIONS,
                       num_parents_mating=NUM_PARENTS_MATING,
                       fitness_func=fitness_func_learning,
                       sol_per_pop=SOL_PER_POP,
                       num_genes= NUM_GENES, # Length of solution array
                       parent_selection_type=PARENT_SELECTION_TYPE,
                       crossover_type=CROSSOVER_TYPE,
                       mutation_type=MUTATION_TYPE,
                       mutation_by_replacement=MUTATION_BY_REPLACEMENT,
                       random_mutation_min_val=RANDOM_MUTATION_MIN_VAL,
                       random_mutation_max_val=RANDOM_MUTATION_MAX_VAL,
                       mutation_percent_genes=MUTATATION_PERCENT_GENES,
                       on_generation=record_gen_fitness_learning,
                       gene_space = GENE_SPACE
                       )

# the agents in this GA cannot learn. They can only inherit weights from GA.
ga_no_learning = pygad.GA(num_generations=NUM_GENERATIONS,
                       num_parents_mating=NUM_PARENTS_MATING,
                       fitness_func=fitness_func_no_learning,
                       sol_per_pop=SOL_PER_POP,
                       num_genes= NUM_GENES, # Length of solution array
                       parent_selection_type=PARENT_SELECTION_TYPE,
                       crossover_type=CROSSOVER_TYPE,
                       mutation_type=MUTATION_TYPE,
                       mutation_by_replacement=MUTATION_BY_REPLACEMENT,
                       random_mutation_min_val=RANDOM_MUTATION_MIN_VAL,
                       random_mutation_max_val=RANDOM_MUTATION_MAX_VAL,
                       mutation_percent_genes=MUTATATION_PERCENT_GENES,
                       on_generation=record_gen_fitness_no_learning,
                       gene_space = GENE_SPACE
                       )

ga_learning.run()
learning_solution, learning_solution_fitness, learning_solution_idx = ga_learning.best_solution()
learning_gamma, learning_alpha, learning_epsilon = learning_solution[-3:]
print("GA + Learning finished running")

ga_no_learning.run()
no_learning_solution, no_learning_solution_fitness, no_learning_solution_idx = ga_learning.best_solution()
no_learning_gamma, no_learning_alpha, no_learning_epsilon = no_learning_solution[-3:]

print("GA + Learning")
print(f'solution: {learning_solution}')
print(f'gamma:{learning_gamma}')
print(f'alpha:{learning_alpha}')
print(f'epsilon:{learning_epsilon}')
print(f'fitness:{learning_solution_fitness}')

print("\nOnly GA")
print(f'solution: {no_learning_solution}')
print(f'gamma:{no_learning_gamma}')
print(f'alpha:{no_learning_alpha}')
print(f'epsilon:{no_learning_epsilon}')
print(f'fitness:{no_learning_solution_fitness}')

# Plot best fitness vs generation count
plt.figure(figsize=(10, 6))
plt.plot(learning_gen_count, np.cumsum(learning_fitness),
         label='GA + learning', color="red")
plt.plot(no_learning_gen_count, np.cumsum(no_learning_fitness),
         label='GA alone', color='blue')
plt.xlabel("# of generations")
plt.ylabel("fitness")
plt.legend()
plt.title("Fitness vs. # of generations")
plt.show()