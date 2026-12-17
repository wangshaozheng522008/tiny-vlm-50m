"""Run only from the repository root. Subcommands automatically resume committed work."""

import argparse
from minillm.v5_expansion import inventory
from minillm.v5_auto_review import audit
from minillm.v5_pretrain_campaign import execute, evaluate
from minillm.v5_pretrain_release import freeze
from minillm.v5_pretrain import diagnose
from minillm.v5_pretrain_score import score


def follow():
    audit(follow=True)


if __name__ == "__main__":
    actions = {
        f.__name__: f
        for f in (inventory, diagnose, freeze, execute, evaluate, audit, follow, score)
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
