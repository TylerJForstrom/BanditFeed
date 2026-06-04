from src.bandits.base import ContextualBandit
from src.bandits.baselines import EpsilonGreedy, Random
from src.bandits.linucb import LinUCB
from src.bandits.neural_linucb import NeuralLinUCB
from src.bandits.thompson import ThompsonLinear

ALGORITHMS = {
    "linucb": LinUCB,
    "thompson": ThompsonLinear,
    "neural_linucb": NeuralLinUCB,
    "epsilon_greedy": EpsilonGreedy,
    "random": Random,
}

__all__ = [
    "ContextualBandit",
    "LinUCB",
    "ThompsonLinear",
    "NeuralLinUCB",
    "EpsilonGreedy",
    "Random",
    "ALGORITHMS",
]
