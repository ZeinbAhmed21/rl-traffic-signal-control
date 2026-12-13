"""Adaptive traffic signal control for a 2 x 2 signalised grid.

The package is split by concern:

    config       episode settings and the demand profile table
    network      topology read from the SUMO network (approaches, neighbours, routes)
    signals      the four green stages and the safety rules that bound them
    demand       seeded vehicle demand for one episode
    env          the TraCI environment: observation, action, reward, step and reset
    controllers  fixed-time baseline and a random policy
    metrics      episode measurements parsed from SUMO output
    run          command line entry point
"""
