"""Compare scene-graph JSON files or folders using the reusable comparison API."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from EasySceneGraphFusion.fusion.comparison import (
    compare_paths,
    format_folder_comparison,
)
from EasySceneGraphFusion.fusion import WuPalmerStandardiser
from EasySceneGraphFusion.fusion.wordnet import install_wordnet
from EasySceneGraphFusion.cli.defaults import _DEFAULT_PREDICATE_SYNONYMS, _DEFAULT_OBJECT_SYNONYMS


def main() -> None:
    parser = ArgumentParser(
        description=(
            "Compare two scene-graph JSON files or matching JSON files in two folders "
            "using fusion-based matching."
        )
    )
    parser.add_argument("graph_a", type=Path, help="Path to the first scene-graph JSON file or folder.")
    parser.add_argument("graph_b", type=Path, help="Path to the second scene-graph JSON file or folder.")
    parser.add_argument("--iou-threshold", type=float, default=0.3, help="minimum IoU for an object match (default: 0.3)",)
    parser.add_argument( "--wup-threshold", type=float, default=0.85, help="Wu-Palmer threshold for label standardisation (default: 0.85)",)
    args = parser.parse_args()

    install_wordnet()
    standardiser = WuPalmerStandardiser(wup_threshold=args.wup_threshold)
    standardiser.set_forced_synonym_maps(
        _DEFAULT_OBJECT_SYNONYMS.copy(), _DEFAULT_PREDICATE_SYNONYMS.copy()
    )
    try:
        result = compare_paths(
            args.graph_a, args.graph_b, standardiser, iou_threshold=args.iou_threshold,
        )
    except ValueError as error:
        parser.error(str(error))
    print(format_folder_comparison(result))


if __name__ == "__main__":
    main()
