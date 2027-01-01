# 在 FreeVideo 里使用 FreeDirector

这个插件让 [FreeVideo](https://github.com/FlashML-org/FreeVideo) 在自己的电脑上运行 FreeDirector 的编辑。

## 安装

1. 安装 FreeVideo：[Windows、Linux](https://github.com/FlashML-org/FreeVideo/blob/main/README.zh-CN.md)。
2. 打开 FreeVideo 的**插件**页，点击右上角的**安装**，粘贴 `https://github.com/FlashML-org/FreeDirector`，再点击**安装**。
3. 打开**无限画布**，在左侧**工作流**中找到 FreeDirector 下面的**视频编辑**，点击放到画布上，换成自己的视频，标出要改的地方，再点击**生成**。

## 使用

1. 给一段视频选**视频编辑**，或者在画布上把视频连到它。
2. 标出要改的东西；要移动它，就把它拖到新位置。
3. 写一句要怎么改，例如“把茶壶改成金色的”，再点生成。

可以替换或复制一样东西，也可以改它的颜色和材质。没标的地方保持原样。结果不合适时，点**换一种做法**，会用另一种方法重画。插件页上的示例工作流可以在画布上打开。

## 和 FreeDirector 自带引擎的不同

- **换一种做法**依次用 FreeDirector 给同一种编辑的其他配方和做法。
- 东西投下的影子等不会自动找出来，没有一起标出就会留下。去掉或移动后，原处可能出现别的东西。
- 要改的东西由人来标；卡片接了自己的 Agent 时可以不标，由它来找。不加载检测和跟踪模型。
- 编辑从做好的视频开始，不用生成过程中留下的状态。
- 使用 FreeVideo 的视频模型和种子，所以同一个种子画出来的和 FreeDirector 里不一样。

## 开发

编辑代码直接从 `freedirector/` 读取，没有复制，也没有改动。

```bash
python -m unittest discover freevideo_plugin/tests                  # 需要 numpy、torch、av 和 Pillow，不用显卡
```
