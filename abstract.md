# Abstract
The Baldwin effect suggests that behaviours gained from learning can eventually become instinctive through evolution. This assignment investigated whether this effect could be observed by examining if behaviours from reinforcement learning could be encoded into genomes through genetic algorithms

When examining how our base agents navigated through simple and complex environments for 50-generation runs in main.py, we discovered that in a simple environment the same weight values would be consistently learned each generation. However, the learned value did not become encoded into the initial value, so the Baldwin effect was not observed. The more complex environment exhibited partial Baldwin effect behaviour. Some initial weights moved slightly closer to the learned weight values, suggesting that they were partially encoded into the genome, but this pattern was not consistent across all weights or runs. Because of this, the evidence is not conclusive enough to prove that the Baldwin effect is present for the complex environment.

![Simple vs. Complex environment](figures/simple_vs_complex/simple%20vs.%20complex%20environment.png)<br>
Weights before and after learning<br>
In learning_vs_no_learning.py, a genetic algorithm with agents that can learn during its lifetime is compared to a genetic algorithm with agents that cannot learn. Both genetic algorithms have the same parameters and were run for the same number of generations. The cumulative fitness of each generation’s best solution was plotted.
![GA + Learning vs. GA alone](figures/learning_vs_no_learning/Figure_1.png)
Plot of cumulative fitness vs number of generations for both genetic algorithms<br>
The cumulative fitness of the learning algorithm consistently stays ahead of the no-learning algorithm. While it seems that evolution alone can eventually reach the performance of learning agents, it does not show that no-learning agents do not need learning. If the Baldwin effect was present, the gap between the two lines should shrink over time as the learning would be encapsulated in the no-learning algorithm’s solutions. However, there seems to be no sign of the Baldwin effect.

In training_vs_no_training.py, a genetic algorithm with learning is run and the best solution found is put through the fitness function twice: once with learning and once without learning. On most runs, the final solution is unable to gain any reward when it cannot learn. This indicates that the genome does not give the agents any built in instinct to get the reward. Rarely, the no-learning run can achieve reward, but not as much as the learning run. Since it is rare, it may be a result of the environment having favourable generation.

Overall, each experiment did not produce conclusive evidence that behaviours from reinforcement learning were successfully encoded into genomes through genetic algorithms. Therefore, they did not conclusively demonstrate the Baldwin effect.
