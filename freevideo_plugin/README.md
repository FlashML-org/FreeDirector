# FreeDirector in FreeVideo

This plugin runs FreeDirector's edits in [FreeVideo](https://github.com/FlashML-org/FreeVideo), on your own computer.

## Install

1. Install FreeVideo for [Windows or Linux](https://github.com/FlashML-org/FreeVideo#getting-started).
2. Open **Plugins** in FreeVideo, press **Install** at the top right, paste `https://github.com/FlashML-org/FreeDirector`, and press **Install**.
3. Open **Canvas**. Under **Workflows** on the left, click **Edit video** below FreeDirector, put in your own video, mark what to change, and press **Generate**.

## Use

1. Choose **Edit video** for a video, or connect the video to it on the canvas.
2. Mark what to change. To move something, drag it to its new place.
3. Say what to change, such as "make the teapot golden", then generate.

It can replace or copy an object and change its colour or material. What is outside the marked place stays as it was. If the result is not right, **Try another way** draws it with another method. The example workflow on the plugin's page can be opened on the canvas.

## Differences from FreeDirector's own engine

- **Try another way** goes through FreeDirector's other recipes and tries for the same edit.
- What an object casts, such as its shadow, is not found and stays unless you mark it too. A removed or moved object can leave something else in its place.
- You mark the object, or your own agent finds it when one is connected to the card; no detector or tracker model is loaded.
- The edit starts from the finished video, not from states kept while it was generated.
- FreeVideo's video model and its seeds are used, so a seed gives another picture than in FreeDirector.

## Development

The edit code is loaded from `freedirector/` and is not copied or changed.

```bash
python -m unittest discover freevideo_plugin/tests                  # needs numpy, torch, av and Pillow; no graphics card
```
