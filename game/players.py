"""Simulated players. They are invented, not recorded: they stand in for people until people play."""
import numpy as np

from game.lie import FLIGHTS, fooled, judge, read, write

# Share of first-time players who try each idea, chosen before any win rate was seen.
FIRST_IDEAS = {"flat": .35, "gentle": .25, "some pens": .15, "too good": .1, "timid": .1, "scribble": .05}
KINDS = {  # level error, slope error and finger wobble as shares of the strip; corrections; wandering
    "first-time": {"level": .09, "slope": .08, "wobble": .025, "fixes": 1},
    "practised": {"level": .06, "slope": .05, "wobble": .02, "fixes": 2},
    "expert": {"level": .04, "slope": .03, "wobble": .015, "fixes": 4},
}


def finger(rng, start, end, kind):
    """One stroke from start to end, with the slow wander of a hand."""
    x = np.linspace(0, 1, FLIGHTS)
    knots = rng.normal(0, kind["wobble"], FLIGHTS // 5)
    return start + (end - start) * x + np.interp(x, np.linspace(0, 1, len(knots)), knots)


def first_try(rng, trend, kind, novice):
    """What a player draws first, seeing only the strips."""
    before = trend[:, -FLIGHTS - 5:-FLIGHTS].mean(axis=1)
    ideas = FIRST_IDEAS if novice else {"flat": .3, "gentle": .7}
    idea = rng.choice(list(ideas), p=list(ideas.values()))
    plan, drawn = rng.normal(0, .05), []
    for pen, joins in enumerate(before):
        start = joins + rng.normal(0, kind["level"])
        rise = {"flat": 0, "gentle": .15, "some pens": .05, "too good": -.4, "timid": .4,
                "scribble": 0}[idea]
        end = joins + rise + plan + rng.normal(0, kind["level"]) + rng.normal(0, kind["slope"])
        line = finger(rng, start, end, kind)
        if idea == "scribble":
            line = joins + np.repeat(rng.normal(0, .25, FLIGHTS // 3), 3)
        if idea == "some pens" and pen and rng.random() < .6:
            line = np.full(FLIGHTS, np.nan)
        drawn.append(line)
    return np.array(drawn), str(idea)


def as_sent(lies, pens):
    """The same rounding a phone does before the lie is judged."""
    return np.array([read(write(lie), pens) for lie in lies])


def play(rng, game, who, count, judge=judge):
    """Many players on one engine. Each sees the meters and may redraw a pen before time runs out."""
    kind = KINDS[who]
    tries = [first_try(rng, game.trend, kind, who == "first-time") for _ in range(count)]
    drawn, ideas = as_sent([t[0] for t in tries], game.pens), [t[1] for t in tries]
    belief, suspicion = judge([game] * count, drawn)
    for _ in range(kind["fixes"]):
        losing = np.flatnonzero(~fooled(belief, suspicion))
        if not len(losing):
            break
        for i in losing:
            level = np.where(np.isnan(drawn[i]), game.trend[:, -FLIGHTS:], drawn[i]).mean(axis=1)
            if suspicion[i].max() > 1:  # pull the odd pen out into line with the others
                pen = np.abs(level - np.median(level)).argmax()
                middle = np.delete(level, pen).mean()
            else:  # not healthy enough: pull the worst pen down
                pen, middle = level.argmax(), level.max() - .15
            tilt = .07 + rng.normal(0, kind["slope"])
            middle += rng.normal(0, kind["level"])
            drawn[i, pen] = finger(rng, middle - tilt, middle + tilt, kind)
        drawn[losing] = as_sent(drawn[losing], game.pens)
        belief[losing], suspicion[losing] = judge([game] * len(losing), drawn[losing])
    return drawn, ideas, belief, suspicion
