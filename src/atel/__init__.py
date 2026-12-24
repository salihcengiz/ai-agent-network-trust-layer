"""ATEL: Agent Trust & Economy Layer.

A thin layer between transport and application that admits agent traffic based on
a verifiable agent identity, a signed delegation chain back to a registered human,
behavioural reputation, and per-message micropayments for agents that have not yet
earned trust.

``atel`` holds the protocol pieces a MEC gateway would run; ``atel.sim`` holds the
simulation used to evaluate them.
"""

__version__ = "0.1.0"
