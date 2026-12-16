"""Run from the repository root with the project installed editable."""

import argparse
from minillm.v5_expansion import inventory
from minillm.v5_pretrain_campaign import execute, evaluate
from minillm.v5_pretrain_release import freeze
from minillm.v5_pretrain import diagnose

if __name__ == "__main__":
    actions = {f.__name__: f for f in (inventory, diagnose, freeze, execute, evaluate)}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
