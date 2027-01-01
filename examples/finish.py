"""Reduce the red channel of a constant-rate video on the CPU."""

import argparse

import freedirector as fd


def grade(index, rgb):
    rgb[:, :, 0] //= 2
    return rgb


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Input video with silence or one AAC track.")
    parser.add_argument("output", help="New MP4 path.")
    args = parser.parse_args()
    editor = fd.Editor.from_pretrained("vdn-h3")
    print(editor.postprocess(video=args.video, output=args.output, transform=grade, workers=2))


if __name__ == "__main__":
    main()
