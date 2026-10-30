"""What happened to the agent's seat this tick, as names a reward can be assigned to.

Every step's ``info["events"]`` is a tuple of these names. The env's own reward is the game's
score; a wrapper that shapes it reads the events, so it never has to undo the score first.
"""

ATE = "ate"
DIED = "died"
EVENTS = (ATE, DIED)
