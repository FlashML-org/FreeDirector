"""Reuse a tracked cutout and its background for two placements on one shot."""

import argparse
import json

from freedirector.harness import call


def run(take, query, *, execute=False):
    layer = call("layer_remove", dict(source=take, query=query, pick="surest", camera="static"),
                 dry_run=not execute)
    result = {"layer": layer}
    # A dry run returns a planned draft path. The NPZ archive only exists after tracking.
    if execute:
        draft, masks = layer["draft"], layer["masks"]
    else:
        draft, masks = layer["out"], "pending-layer-masks.npz"
        result["pending"] = {masks: "Use layer_remove.masks when the job runs."}

    for label, dx in (("left", -0.1), ("right", 0.1)):
        args = dict(original=take, edited=draft, masks=masks, place=dict(path=[[0, dx, 0]]))
        placed = call("composite", args, dry_run=not execute)
        layer_video = placed["video"] if execute else placed["out"]
        export = call("export_video", dict(edited=take, layer_video=layer_video, start=0), dry_run=not execute)
        result[label] = dict(composite=placed, export=export)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", help="Finished generated or imported take ID.")
    parser.add_argument("--query", required=True, help="One moving subject on a static background.")
    parser.add_argument("--execute", action="store_true", help="Run tracking, placement and export.")
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))


if __name__ == "__main__":
    main()
