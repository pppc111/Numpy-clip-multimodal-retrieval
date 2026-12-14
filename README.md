# Final Project（P4）：NumPy 图文编码与检索

本项目完成 OpenCLIP ViT-B-32 的 NumPy 图像编码、文本编码、相似度和对比损失，并提供本地 FastAPI 网页。网页支持文字搜图、上传图片搜文、Top-k 排序和 Matplotlib 分数柱状图。

| 练习      | 文件与方法                                                 | 已填写步骤 | 内容                |
| ------- | ----------------------------------------------------- | -----:| ----------------- |
| TODO-01 | `image_encoder.py` / `ImageEncoder.patchify`          | 3     | Patch 分块与轴顺序      |
| TODO-02 | `image_encoder.py` / `MultiHeadAttention.split_heads` | 2     | 多头拆分              |
| TODO-03 | `image_encoder.py` / `MultiHeadAttention.__call__`    | 11    | Q/K/V、注意力分数、系数与输出 |
| TODO-04 | `image_encoder.py` / `TransformerBlock.__call__`      | 8     | Norm、MLP 与两次残差    |
| TODO-05 | `image_encoder.py` / `ImageEncoder.embed`             | 3     | Patch 投影、CLS 与位置  |
| TODO-06 | `image_encoder.py` / `ImageEncoder.__call__`          | 7     | 图像编码与单位化          |
| TODO-07 | `text_encoder.py` / `TextEncoder.__call__`            | 4     | 因果文本编码与 EOT 池化    |
| TODO-08 | `clip.py` / `CLIP.similarity`                         | 1     | 图文相似度             |
| TODO-09 | `clip.py` / `CLIP.contrastive_loss`                   | 6     | 对称 CLIP 目标函数      |

## 启动网页

在本 README 所在目录运行：

```powershell
python -m pip install -r requirements-web.txt
python -B -m uvicorn app:app --host 127.0.0.1 --port 8765
```

保持 PowerShell 窗口运行，在浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)，结束时在终端按 Ctrl+C。文字模式输入 `a panda`，图片模式选择 `demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg`。默认 Top-3，两种查询的第一名均为第 08 行，实测余弦分数分别为 0.713280 和 0.811886。分数图按数据库行号显示全部十条分数，橙色代表最高分。结果卡片按分数降序排列。

`gallery/records.json` 和 `gallery/features.npz` 已随本地应用生成。图库或权重有变动时，先停止服务，在项目目录运行 `python -B build_gallery.py`，再启动服务。程序会读取 `demo_data/cases.json`，用同一个模型分别编码图片与完整 caption + headline，并将两类特征按相同行序存为两个 `[10,512]` 数组。服务启动时读取特征库，每次检索只编码新查询。

| 文件                 | 用途                              |
| ------------------ | ------------------------------- |
| `build_gallery.py` | 离线构建图库 JSON 和 NPZ               |
| `retrieval.py`     | 读取特征库、检验行序对应关系并进行双向检索           |
| `app.py`           | FastAPI 路由、图片上传与 Matplotlib 分数图 |
| `static/`          | 网页、查询操作与结果显示                    |

部署目录需保留课程提供的完整 `openclip.npz` 和 `demo_data/`。网页在 Windows、Python 3.14.6 下实测，模型和搜索均可在 CPU 本地运行。

## 命令行检查

使用 Python 3.9 或更新版本；仅需 NumPy 和 Pillow。无需 GPU。先安装依赖，再在本 README 所在目录运行命令：

```bash
python -m pip install -r requirements.txt
python -B test.py --check
python -B test.py --text "a person riding a bicycle"
python -B test.py --image "demo_data/images/n24_017ea726-ccc3-5ace-840d-11dac408bbea.jpg"
python -B test.py --interactive
python -B test.py --text "a basketball player" --output results
```

直接运行 `python -B test.py` 会进入连续交互，输入 `q` 退出。文搜图返回最佳图片路径，图搜文返回最佳 caption 和 headline。可以从其他目录用脚本的相对路径启动，模型和演示数据会按脚本位置查找。查询图片及 `--output` 路径按当前工作目录解释。

## 复用已完成的 P1 图像编码器

已将**先前完成的 P1 `image_encoder.py`** 与 P1 给定的 **`helpers.py`** 一起复制到本目录，覆盖对应文件。两版 P4 都已附带同一份给定 `helpers.py`，它是 P1 的数值辅助代码，供复用时直接导入。

`ImageEncoder(weights)`、`LayerNorm`、`TransformerBlock(weights, prefix, heads)` 及 `causal` 开关保持兼容。覆盖后继续使用本包完整的 `openclip.npz`，并运行 `python -B test.py --check`；P1 的仅图像参数文件不能替换它。保留本包 `text_encoder.py`、`clip.py` 和预处理/检查入口，继续完成 TODO-07 至 TODO-09。基础学生包仍保留原九组、45 处空位；复用自己已完成的 P1 是另一条完成图像部分的路径。

## 模型与文件

图像输入为 `[B,3,224,224]`，文本输入为 `[B,77]`；图像和文本各输出归一化的 `[B,512]`。使用现有完整微调权重，图像塔 12 层、宽度 768、12 个头；文本塔 12 层、宽度 512、8 个头。保留原有英文 Step 注释及尺寸约定，使用基础 NumPy 与 Python 完成题目。

- 六个原始 Python 模块：图像/文本预处理、图像/文本编码、CLIP 运算、检索与检查入口；另附给定 `helpers.py`，供复用完成的 P1 图像编码器。
- `openclip.npz`：原有完整图像与文本参数及 BPE merges，两版相同不在代码仓库中，从课程包取得，不要用 P1 的仅图像权重替代。
- `requirements.txt`：命令行依赖 NumPy、Pillow。`requirements-web.txt` 另外包含网页和分数图依赖。
- 根目录 `data.csv`：原始 20,000 条记录，字节不变；用于保留完整数据来源。
- `demo_data/data.csv`：按既有十条案例顺序抽取的完整源记录，包含原始文本、网址与图片 SHA-256。
- `demo_data/images/`、`cases.json`、`reference.npz`：完整的十案例本地运行材料，参考来自已有教师 FP32 文件。
- `SOURCE-MANIFEST.json`：每个文件的来源、SHA-256、复制/链接动作与有意改动。

本便携发放包只附十条演示的图片与运行材料；`test.py` 的外部 `--full-gallery` 模式已移除。根 CSV 保留 20,000 条原始记录，并不表示随包附带全部图片或全量候选特征。训练工程及大数据训练材料未附带；这里保留原推理与目标函数练习。

运行、检查均使用本地文件，无需联网。十个精选案例用于代码核对，不代表完整数据集准确率。请保留整个目录结构，并将 `openclip.npz` 与六个原始模块及 `helpers.py` 置于同一目录；`demo_data/` 不可拆走。数据恢复说明见 [demo_data/README.md](demo_data/README.md)。

## 完成与提交

运行 `python -B test.py --check` 可复验教师参考和十条精选检索案例。网页验收覆盖两种查询、Top-1/3/5、十条候选分数、空文字、无效图片、超范围 Top-k 和重启读库。运行记录、网页截图及报告在 [report](report/)。
