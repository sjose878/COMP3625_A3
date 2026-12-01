# Abstract

Experiments to try:
-Give agents 4 directions, 1 direction leads to the goal/hazard. Will a population of newly born agents from a late generation react to goal/hazard without training?       
-Implement custom scenarios with a dictionary.
    Collect 2 populations: first generation agents with initial policies, final generation agents with initial policies.

    Put the populations of agents in a scenario where there is a goal/hazard to their left. Get the average weights for that scenario.
     
    Hypothesis test: compare the weights of the 2 populations: First gen and final gen.
    Null hypothesis: First gen mean = final gen mean.
    Alt hypothesis: First gen mean < last gen mean.

    If we reject null hypothesis, then Baldwin effect is present. If fail to reject null hypothesis, then Baldwin effect is not present

PRIORITY RN
-Calculate the agents improvement from initial to learned policy. (reward before and after) If improvement shrinks over number of generations, Baldwin effect is present?

Additional experiments that don't directly indicate the Baldwin effect
-Would a population of agents with learning and GA learn to get more rewards in a fewer number of generations than a population of agents that only use GA?

